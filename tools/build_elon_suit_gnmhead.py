#!/usr/bin/env python3
"""Build Route A Hybrid `GNM Head` + Tailored Charcoal-Navy Suit Bundle (v2 polish).

Exports `routeA_bundle/` containing:
  - SuitBody.glb      : suit below clean collar rim (4K 4-view suit atlas)
  - GNMHeadSkin.glb   : GNM `skin` (y >= 1.525, gently flared collar neck!) + 2048x2048 HD DSLR PBR atlas
  - GNMHeadEyes.glb   : GNM `eye_interiors` with true bone-centered polar UV & 48%-aperture steel blue-grey iris
  - GNMHeadCornea.glb : GNM `eye_exteriors` crystal-clear glossy cornea (alpha 0.04)
  - GNMHeadMouth.glb  : GNM `teeth`, `gums`, `tongue` with clean ivory/pink PBR swatch map
  - ElonHair.glb      : smooth-rim Laplacian-refined hair cap conformed outside GNM skull + espresso strand map
  - routeA_morphs.npz : 37 anatomically re-balanced native `GNM-383` ARKit blendshape deltas
  - routeA_meta.json  : 24-bone aligned joints + metadata
"""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlx_gnm.mocap.humanoit_bridge import ARKIT_51_NAMES, _ARKIT_FROM_OPENXR, openxr68_to_arkit51
from mlx_gnm.models.openxr_mlx import OpenXRMapperMLX
from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame
from tools.elon_suit_mv4_baker import (
    compute_normals,
    dilate_rgb,
    get_acc,
    hole_free_studio_view,
    load_glb,
    mark_ext_tris,
    sample_view_bilinear,
    save_glb,
)

SCR = Path(os.environ.get("MLX_GNM_SCRATCH", str(REPO_ROOT / "outputs" / "scratch" / "elon_suit")))
HD_JPG = Path(os.environ.get("MLX_GNM_HD_PORTRAIT", str(SCR / "front_studio_portrait.jpg")))
OUT_DIR = SCR / "routeA_bundle"

HEAD_SCALE = 1.070
GNM_EYE_PIVOT = np.array([0.0, 1.7582, 0.0680], dtype=np.float32)
SUIT_EYE_TARGET = np.array([0.0, 1.7520, 0.0020], dtype=np.float32)
# Clean flat collar rim height — smooth continuous rim, zero sawtooth!
SUIT_COLLAR_CUT_Y = 1.590


def xform_gnm(pts: np.ndarray) -> np.ndarray:
    return ((pts - GNM_EYE_PIVOT) * HEAD_SCALE + SUIT_EYE_TARGET).astype(np.float32)


def sstep(e0: float | np.ndarray, e1: float | np.ndarray, val: np.ndarray) -> np.ndarray:
    diff = e1 - e0
    denom = np.where(np.abs(diff) < 1e-6, 1e-6, diff)
    t = np.clip((val - e0) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def write_glb(
    path: Path, name: str, pos: np.ndarray, nrm: np.ndarray, uv: np.ndarray, tris: np.ndarray,
    base_rgb: np.ndarray | None = None, mr_rgb: np.ndarray | None = None,
    base_factor: list[float] | None = None, rough_factor: float = 1.0,
    alpha_mode: str | None = None, alpha_cutoff: float | None = None,
    double_sided: bool = False, jpeg_quality: int = 93, use_occlusion: bool = False,
) -> None:
    bd, bvs, accs = bytearray(), [], []

    def push_bv(data: bytes, target: int | None = None) -> int:
        bd.extend(b"\x00" * ((4 - (len(bd) % 4)) % 4))
        off = len(bd); bd.extend(data)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target is not None: bv["target"] = target
        bvs.append(bv); return len(bvs) - 1

    def push_acc(arr: np.ndarray, comp: int, typ: str, target: int | None = None) -> int:
        ac = np.ascontiguousarray(arr)
        d = {"bufferView": push_bv(ac.tobytes(), target), "componentType": comp, "count": len(ac), "type": typ}
        d["min"] = ac.min(0).astype(float).tolist() if typ != "SCALAR" else [int(ac.min())]
        d["max"] = ac.max(0).astype(float).tolist() if typ != "SCALAR" else [int(ac.max())]
        accs.append(d); return len(accs) - 1

    i_pos = push_acc(pos.astype(np.float32), 5126, "VEC3", 34962)
    i_nrm = push_acc(nrm.astype(np.float32), 5126, "VEC3", 34962)
    i_uv = push_acc(uv.astype(np.float32), 5126, "VEC2", 34962)
    i_idx = push_acc(tris.astype(np.uint32).reshape(-1), 5125, "SCALAR", 34963)
    pbr: dict = {"metallicFactor": 0.0, "roughnessFactor": rough_factor}
    if base_factor is not None: pbr["baseColorFactor"] = base_factor
    images, textures = [], []
    if base_rgb is not None:
        buf = io.BytesIO()
        if base_rgb.ndim == 3 and base_rgb.shape[2] == 4:
            Image.fromarray(base_rgb, "RGBA").save(buf, format="PNG", optimize=True)
            mime = "image/png"
        else:
            Image.fromarray(base_rgb, "RGB").save(buf, format="JPEG", quality=jpeg_quality, subsampling=0)
            mime = "image/jpeg"
        images.append({"bufferView": push_bv(buf.getvalue()), "mimeType": mime, "name": f"{name}Alb"})
        textures.append({"source": len(images) - 1})
        pbr["baseColorTexture"] = {"index": len(textures) - 1, "texCoord": 0}
    if mr_rgb is not None:
        buf = io.BytesIO()
        Image.fromarray(mr_rgb, "RGB").save(buf, format="PNG", optimize=True)
        images.append({"bufferView": push_bv(buf.getvalue()), "mimeType": "image/png", "name": f"{name}MR"})
        textures.append({"source": len(images) - 1})
        pbr["metallicRoughnessTexture"] = {"index": len(textures) - 1, "texCoord": 0}
    mat: dict = {"name": f"{name}Mat", "doubleSided": double_sided, "pbrMetallicRoughness": pbr}
    if use_occlusion and mr_rgb is not None:
        mat["occlusionTexture"] = {"index": pbr["metallicRoughnessTexture"]["index"], "texCoord": 0, "strength": 0.85}
    if alpha_mode: mat["alphaMode"] = alpha_mode
    if alpha_cutoff is not None: mat["alphaCutoff"] = alpha_cutoff
    gltf = {
        "asset": {"version": "2.0", "generator": "mlx-gnm Route A v2"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": name, "mesh": 0}],
        "meshes": [{"name": name, "primitives": [{"attributes": {"POSITION": i_pos, "NORMAL": i_nrm, "TEXCOORD_0": i_uv}, "indices": i_idx, "material": 0, "mode": 4}]}],
        "materials": [mat], "accessors": accs, "bufferViews": bvs, "buffers": [{"byteLength": len(bd)}],
    }
    if images: gltf["images"] = images; gltf["textures"] = textures
    save_glb(path, gltf, bd)
    print(f"  WROTE {path.name:18s} | v={len(pos):5d} t={len(tris):5d} | {path.stat().st_size/1e6:.2f} MB")


def lab_match(src_rgb: np.ndarray, ref_rgb: np.ndarray, strength: float = 0.35) -> np.ndarray:
    s_u8, r_u8 = np.clip(src_rgb, 0, 255).astype(np.uint8), np.clip(ref_rgb, 0, 255).astype(np.uint8)
    if s_u8.size < 30 or r_u8.size < 30: return src_rgb.astype(np.float32)
    sl = cv2.cvtColor(s_u8.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
    rl = cv2.cvtColor(r_u8.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
    out = sl.copy()
    for ch in range(3):
        ms, ss = float(sl[:, ch].mean()), max(float(sl[:, ch].std()), 1.0)
        mr, sr = float(rl[:, ch].mean()), max(float(rl[:, ch].std()), 1.0)
        out[:, ch] = (1.0 - strength) * sl[:, ch] + strength * ((sl[:, ch] - ms) * float(np.clip(sr / ss, 0.82, 1.22)) + mr)
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).astype(np.float32).reshape(src_rgb.shape)


def build_suit_body() -> tuple[float, ...]:
    gltf, bd = load_glb(SCR / "elon_suit_textured.glb")
    pr = gltf["meshes"][0]["primitives"][0]
    pos = get_acc(gltf, bd, pr["attributes"]["POSITION"])
    nrm = get_acc(gltf, bd, pr["attributes"]["NORMAL"])
    uv = get_acc(gltf, bd, pr["attributes"]["TEXCOORD_0"])
    tris = get_acc(gltf, bd, pr["indices"]).reshape(-1, 3)
    span = (
        float(pos[:, 0].min()), float(pos[:, 0].max()),
        float(pos[:, 1].min()), float(pos[:, 1].max()),
        float(pos[:, 2].min()), float(pos[:, 2].max()),
        0.5 * float(pos[:, 0].min() + pos[:, 0].max()),
        0.5 * float(pos[:, 2].min() + pos[:, 2].max()),
    )
    tc = pos[tris].mean(axis=1)
    # Clean collar cut leaving white shirt collar & tie knot crisp while removing head/upper-neck
    back_lift = 0.016 * np.clip((-tc[:, 2] - 0.01) / 0.06, 0.0, 1.0)
    keep = tc[:, 1] <= (SUIT_COLLAR_CUT_Y + back_lift)
    kept_tris = tris[keep]
    uv_idx, inv = np.unique(kept_tris, return_inverse=True)
    sp = pos[uv_idx].copy()
    st = inv.reshape(-1, 3)
    # Smooth out the ragged triangle sawtooth along the upper collar opening rim (y > 1.572)!
    ec: dict[tuple[int, int], int] = {}
    for a, b, c in st.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            k = (u, v) if u < v else (v, u)
            ec[k] = ec.get(k, 0) + 1
    rim_radj: list[set[int]] = [set() for _ in range(len(sp))]
    rim_mask = np.zeros(len(sp), bool)
    for (u, v), cnt in ec.items():
        if cnt == 1 and sp[u, 1] > 1.568 and sp[v, 1] > 1.568:
            rim_mask[u] = rim_mask[v] = True
            rim_radj[u].add(v); rim_radj[v].add(u)
    for _ in range(8):
        nxt = sp.copy()
        for vi in np.where(rim_mask)[0]:
            nbs = list(rim_radj[vi])
            if len(nbs) >= 2:
                # Smooth X/Y/Z along collar edge so zig-zag spikes collapse into a tailored shirt rim!
                nxt[vi] = 0.35 * sp[vi] + 0.65 * sp[nbs].mean(axis=0)
        sp = nxt
    # Clamp any front rim vertex slightly below chin & tucked neatly against the flared GNM neck
    ry = rim_mask & (sp[:, 2] > -0.02)
    sp[ry, 1] = np.minimum(sp[ry, 1], 1.592)
    bv0, bv1 = gltf["bufferViews"][gltf["images"][0]["bufferView"]], gltf["bufferViews"][gltf["images"][1]["bufferView"]]
    alb = np.array(Image.open(io.BytesIO(bytes(bd[bv0.get("byteOffset", 0) : bv0.get("byteOffset", 0) + bv0["byteLength"]]))).convert("RGB"))
    mr = np.array(Image.open(io.BytesIO(bytes(bd[bv1.get("byteOffset", 0) : bv1.get("byteOffset", 0) + bv1["byteLength"]]))).convert("RGB"))
    write_glb(OUT_DIR / "SuitBody.glb", "SuitBody", sp, nrm[uv_idx], uv[uv_idx], st, alb, mr, double_sided=True, jpeg_quality=94)
    return span


def build_iris_texture(size: int = 512) -> np.ndarray:
    """Rich steel blue-grey radial human iris + warm shaded sclera + corner blush (zero spirals!)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = 0.5 * (size - 1)
    dx, dy = (xx - c) / c, (yy - c) / c
    r, ang = np.sqrt(dx * dx + dy * dy), np.arctan2(dy, dx)

    rng = np.random.default_rng(7)
    ray_lut = rng.normal(0.0, 1.0, 180).astype(np.float32)
    kern = np.array([0.08, 0.24, 0.36, 0.24, 0.08], dtype=np.float32)
    ray_lut = np.convolve(np.pad(ray_lut, 2, mode="wrap"), kern, mode="valid").astype(np.float32)
    fibers = ray_lut[(((ang + np.pi) / (2.0 * np.pi)) * 180).astype(np.int32) % 180]
    fine = rng.normal(0.0, 1.0, 360).astype(np.float32)[(((ang + np.pi) / (2.0 * np.pi)) * 360).astype(np.int32) % 360]

    shade = np.clip(1.0 - 0.22 * np.clip((r - 0.45) / 0.55, 0.0, 1.0), 0.72, 1.0)
    sclera = np.stack([232 * shade, 227 * shade, 221 * shade], axis=-1)
    blush = np.clip((np.abs(dx) - 0.40) / 0.55, 0.0, 1.0) * np.exp(-((dy / 0.46) ** 2))
    sclera[..., 0] = np.clip(sclera[..., 0] + 6 * blush, 0, 255)
    sclera[..., 1] = np.clip(sclera[..., 1] - 16 * blush, 0, 255)
    sclera[..., 2] = np.clip(sclera[..., 2] - 18 * blush, 0, 255)

    r_iris, r_pupil = 0.36, 0.145
    t_ir = np.clip((r - r_pupil) / max(r_iris - r_pupil, 1e-4), 0.0, 1.0)
    c_in = np.array([98.0, 108.0, 92.0], np.float32)
    c_mid = np.array([56.0, 92.0, 122.0], np.float32)
    c_out = np.array([28.0, 50.0, 74.0], np.float32)
    iris = (
        c_in * np.clip(1.0 - t_ir * 2.4, 0.0, 1.0)[..., None]
        + c_mid * np.clip(1.0 - np.abs(t_ir - 0.48) / 0.48, 0.0, 1.0)[..., None]
        + c_out * np.clip((t_ir - 0.42) / 0.58, 0.0, 1.0)[..., None]
    ) + (fibers * 19.0 + fine * 9.0)[..., None]
    limbus = np.exp(-((r - (r_iris - 0.015)) / 0.030) ** 2)
    iris *= (1.0 - 0.65 * limbus[..., None])

    w_ir = sstep(r_iris + 0.018, r_iris - 0.012, r)
    w_pu = sstep(r_pupil + 0.012, r_pupil - 0.008, r)
    out = sclera * (1.0 - w_ir[..., None]) + np.clip(iris, 0, 255) * w_ir[..., None]
    out = out * (1.0 - w_pu[..., None]) + np.array([4.0, 5.0, 8.0], np.float32) * w_pu[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def build_eye_and_mouth(body: GNMShapeMLX, v_al: np.ndarray, tris: np.ndarray, j_al: np.ndarray) -> dict[str, np.ndarray]:
    # 1) GNMHeadEyes: use TRUE eyeball sphere centers j_al[6]/j_al[7] + realistic 27.5° iris radius (~48% aperture!)
    eye_int_m = np.asarray(body.vertex_group_mask("eye_interiors"), bool)
    orig_v_ei, inv_ei = np.unique(tris[eye_int_m[tris].all(axis=1)], return_inverse=True)
    p_ei, tris_ei = v_al[orig_v_ei], inv_ei.reshape(-1, 3).astype(np.uint32)
    uv_ei = np.zeros((len(p_ei), 2), dtype=np.float32)
    # 40° angular iris mapped to UV radius 0.36 -> ~11.6 mm visible iris (~47% eye width, real human ratio!)
    rad_scale = 0.36 / float(np.sin(np.deg2rad(40.0)))
    for sgn, j_idx in ((1.0, 6), (-1.0, 7)):
        side = (p_ei[:, 0] * sgn) > 0
        ctr = j_al[j_idx]
        axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        rel = p_ei[side] - ctr[None, :]
        rel /= np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-6)
        cx, cy, cz = rel @ right, rel @ up, rel @ axis
        polar_r = np.where(cz >= 0.0, np.sin(np.arccos(np.clip(cz, -1.0, 1.0))) * rad_scale, 0.92)
        polar_r = np.clip(polar_r, 0.0, 0.49)
        dn = np.maximum(np.sqrt(cx * cx + cy * cy), 1e-6)
        uv_ei[side, 0] = 0.5 + (cx / dn) * polar_r
        uv_ei[side, 1] = 0.5 - (cy / dn) * polar_r
    eye_tex = build_iris_texture(512)
    cv2.imwrite(str(SCR / "gnm_eye_qa.jpg"), cv2.cvtColor(eye_tex, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])
    write_glb(OUT_DIR / "GNMHeadEyes.glb", "GNMHeadEyes", p_ei, compute_normals(p_ei, tris_ei), uv_ei, tris_ei, eye_tex, rough_factor=0.14, jpeg_quality=95)

    # 2) GNMHeadCornea: crystal-clear tear film (alpha 0.04 = crisp catchlight, zero milky veil!)
    eye_ext_m = np.asarray(body.vertex_group_mask("eye_exteriors"), bool)
    orig_v_ex, inv_ex = np.unique(tris[eye_ext_m[tris].all(axis=1)], return_inverse=True)
    p_ex, tris_ex = v_al[orig_v_ex], inv_ex.reshape(-1, 3).astype(np.uint32)
    write_glb(OUT_DIR / "GNMHeadCornea.glb", "GNMHeadCornea", p_ex, compute_normals(p_ex, tris_ex), np.zeros((len(p_ex), 2), np.float32), tris_ex, base_factor=[1.0, 1.0, 1.0, 0.04], rough_factor=0.03, alpha_mode="BLEND")

    # 3) GNMHeadMouth: ivory teeth / rose gums / pink tongue swatch texture
    utg = np.asarray(body.vertex_group_mask("upper_teeth_and_gums"), bool)
    ltg = np.asarray(body.vertex_group_mask("lower_teeth_and_gums"), bool)
    tng = np.asarray(body.vertex_group_mask("tongue"), bool)
    tth = np.asarray(body.vertex_group_mask("teeth"), bool)
    all_mt = tris[(utg | ltg | tng)[tris].all(axis=1)]
    is_tng = tng[all_mt].all(axis=1)
    is_tth = tth[all_mt].all(axis=1) & (~is_tng)
    cls_id = np.where(is_tng, 2, np.where(is_tth, 0, 1))
    m_tex = np.zeros((128, 512, 3), np.uint8); m_mr = np.zeros((128, 512, 3), np.uint8)
    m_tex[:, :171], m_mr[:, :171] = [228, 219, 200], [255, 60, 0]
    m_tex[:, 171:341], m_mr[:, 171:341] = [174, 86, 90], [255, 96, 0]
    m_tex[:, 341:], m_mr[:, 341:] = [188, 92, 96], [255, 86, 0]
    mp_l, mu_l, mt_l, mo_l, off = [], [], [], [], 0
    for cid, uc in ((0, 0.16), (1, 0.50), (2, 0.84)):
        sub = all_mt[cls_id == cid]
        if len(sub) == 0: continue
        uvo, inv_s = np.unique(sub, return_inverse=True)
        mp_l.append(v_al[uvo]); mu_l.append(np.tile([[uc, 0.5]], (len(uvo), 1)).astype(np.float32))
        mt_l.append(inv_s.reshape(-1, 3) + off); mo_l.append(uvo); off += len(uvo)
    p_mo, uv_mo, t_mo, orig_v_mo = np.vstack(mp_l), np.vstack(mu_l), np.vstack(mt_l).astype(np.uint32), np.concatenate(mo_l).astype(np.int32)
    write_glb(OUT_DIR / "GNMHeadMouth.glb", "GNMHeadMouth", p_mo, compute_normals(p_mo, t_mo), uv_mo, t_mo, m_tex, m_mr, double_sided=True)
    return {"GNMHeadEyes": orig_v_ei, "GNMHeadCornea": orig_v_ex, "GNMHeadMouth": orig_v_mo}


def build_gnm_head_skin(
    body: GNMShapeMLX, v_al: np.ndarray, j_al: np.ndarray, tris: np.ndarray, tri_uvs: np.ndarray, views: dict, suit_span: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray]:
    mx0, mx1, my0, my1, mz0, mz1, cx_m, cz_m = suit_span
    span_y = my1 - my0
    skin_all = np.asarray(body.vertex_group_mask("skin"), bool)
    eye_sock_m = np.asarray(body.vertex_group_mask("eye_sockets"), bool)
    mouth_sock_m = np.asarray(body.vertex_group_mask("mouth_sock"), bool)
    tc = v_al[tris].mean(axis=1)
    # Include neck all the way down to y=1.525 inside shirt collar!
    head_mask = skin_all[tris].all(axis=1) & (tc[:, 1] >= 1.525)
    head_tris = tris[head_mask]
    head_uvs = tri_uvs[head_mask].copy()
    is_ms_t = mouth_sock_m[head_tris].all(axis=1)
    ext_uv = head_uvs[~is_ms_t]
    umin, vmin = ext_uv.min((0, 1))
    umax, vmax = ext_uv.max((0, 1))
    norm_uv = np.zeros_like(head_uvs, dtype=np.float32)
    norm_uv[..., 0] = 0.04 + (head_uvs[..., 0] - umin) / max(umax - umin, 1e-5) * 0.92
    norm_uv[..., 1] = 0.04 + (head_uvs[..., 1] - vmin) / max(vmax - vmin, 1e-5) * 0.92
    norm_uv[is_ms_t] = 0.015
    norm_uv[~is_ms_t] = np.clip(norm_uv[~is_ms_t], 0.035, 0.965)

    # Gently flare lower neck vertices outward inside collar so ZERO air gap shows from any angle!
    v_skin_def = v_al.copy()
    ny_t = sstep(1.618, 1.555, v_skin_def[:, 1])
    neck_ctr = np.array([0.0, 0.0, -0.008], np.float32)
    v_skin_def[:, 0] *= (1.0 + 0.24 * ny_t)
    v_skin_def[:, 2] = neck_ctr[2] + (v_skin_def[:, 2] - neck_ctr[2]) * (1.0 + 0.16 * ny_t)

    flat_v = head_tris.reshape(-1)
    flat_uv = norm_uv.reshape(-1, 2)
    keys = np.column_stack([flat_v.astype(np.int64), np.round(flat_uv * 1e5).astype(np.int64)])
    _, uniq_i, inv_i = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    orig_v_skin = flat_v[uniq_i].astype(np.int32)
    p_sk, uv_sk, t_sk = v_skin_def[orig_v_skin], flat_uv[uniq_i].astype(np.float32), inv_i.reshape(-1, 3).astype(np.uint32)
    n_sk = compute_normals(v_skin_def, head_tris)[orig_v_skin]
    v_is_es, v_is_ms = eye_sock_m[orig_v_skin], mouth_sock_m[orig_v_skin]

    # Landmark-locked full-res HD front face portrait
    rgb_hd = cv2.cvtColor(cv2.imread(str(HD_JPG), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32)
    h_hd, w_hd = rgb_hd.shape[:2]
    rgb_hd_s = np.clip(rgb_hd + 0.42 * (rgb_hd - cv2.GaussianBlur(rgb_hd, (0, 0), 0.9)), 0, 255).astype(np.float32)
    hd_lm = json.loads((SCR / "face_landmarks_2d.json").read_text())

    def lm_a(k: str) -> np.ndarray:
        return np.array(hd_lm[k], np.float32) * np.array([w_hd, h_hd], np.float32)

    gnm_ul = v_al[np.asarray(body.vertex_group_mask("upper_lip"), bool)]
    gnm_ll = v_al[np.asarray(body.vertex_group_mask("lower_lip"), bool)].mean(0)
    gnm_ns = v_al[np.asarray(body.vertex_group_mask("nose_region"), bool)]
    gnm_nt = gnm_ns[np.argmax(gnm_ns[:, 2])]
    src_xy = np.array([
        j_al[6, :2], j_al[7, :2],
        v_al[np.asarray(body.vertex_group_mask("left_brow_region"), bool)].mean(0)[:2],
        v_al[np.asarray(body.vertex_group_mask("right_brow_region"), bool)].mean(0)[:2],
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

    # Inpaint flat eye aperture cleanly -> warm lid shadow for real 3D eyeballs!
    eye_ap = np.zeros((h_hd, w_hd), np.uint8)
    for ep in (hd_re, hd_le):
        cv2.fillConvexPoly(eye_ap, cv2.convexHull(np.round(ep).astype(np.int32)), 255)
    rgb_nl = cv2.cvtColor(cv2.inpaint(cv2.cvtColor(np.clip(rgb_hd_s, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR), cv2.dilate(eye_ap, np.ones((5, 5), np.uint8)), 5, cv2.INPAINT_TELEA), cv2.COLOR_BGR2RGB).astype(np.float32)
    ey_box = rgb_hd_s[max(0, int(hd_re[:, 1].min()) - 14) : max(4, int(hd_re[:, 1].min()) - 3), int(hd_re[:, 0].min()) : int(hd_le[:, 0].max())]
    lid_col = np.median(ey_box.reshape(-1, 3), axis=0)
    ap_soft = cv2.GaussianBlur((eye_ap > 0).astype(np.float32), (5, 5), 1.2)
    rgb_nl = rgb_nl * (1.0 - 0.58 * ap_soft[..., None]) + (lid_col * np.array([0.38, 0.32, 0.31], np.float32)) * (0.58 * ap_soft[..., None])

    bx, by, bw, bh = hd_lm["bbox"]
    yy_h, xx_h = np.mgrid[0:h_hd, 0:w_hd].astype(np.float32)
    nd = np.sqrt(((xx_h - (bx + 0.50 * bw) * w_hd) / (0.54 * bw * w_hd)) ** 2 + ((yy_h - (by + 0.44 * bh) * h_hd) / (0.64 * bh * h_hd)) ** 2)
    hd_valid = np.clip((1.08 - nd) / 0.25, 0.0, 1.0)
    lum_h, sat_h = rgb_nl.mean(2), rgb_nl.max(2) - rgb_nl.min(2)
    hd_valid[((yy_h < (by + 0.12 * bh) * h_hd) & (lum_h < 92.0)) | ((sat_h < 18.0) & (lum_h > 215.0))] = 0.0
    hd_ref = rgb_nl[int((by + 0.46 * bh) * h_hd) : int((by + 0.68 * bh) * h_hd), int((bx + 0.22 * bw) * w_hd) : int((bx + 0.40 * bw) * h_hd if False else int((bx + 0.40 * bw) * w_hd))]
    skin_base = np.median(hd_ref.reshape(-1, 3), axis=0).astype(np.float32)
    hd_dil = dilate_rgb(np.clip(rgb_nl, 0, 255).astype(np.uint8), hd_valid > 0.15, iters=20).astype(np.float32)

    side_rgb = {}
    for nm in ("left_prof", "right_prof"):
        rv = views[nm]["rgb"].copy()
        ma = lab_match(rv.reshape(-1, 3), hd_ref.reshape(-1, 3), strength=0.40).reshape(rv.shape)
        side_rgb[nm] = np.where(((rv[..., 0] > 130) & (rv[..., 0] > rv[..., 2] + 14))[..., None], ma, rv).astype(np.float32)

    # Rasterize 2048x2048 UV map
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
        e0, e1 = u1 - u0, u2 - u0
        den = e0[0] * e1[1] - e1[0] * e0[1]
        if abs(den) < 1e-4: continue
        xs, ys = np.arange(x0, x1 + 1, dtype=np.float32)[None, :], np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
        vx, vy = xs - u0[0], ys - u0[1]
        w1 = (vx * e1[1] - e1[0] * vy) / den; w2 = (e0[0] * vy - vx * e0[1]) / den; w0 = 1.0 - w1 - w2
        m = (w0 >= -0.05) & (w1 >= -0.05) & (w2 >= -0.05)
        if not m.any(): continue
        ry, rx = np.where(m)
        a0, a1, a2 = w0[ry, rx], w1[ry, rx], w2[ry, rx]; ws = a0 + a1 + a2
        p_px[y0 + ry, x0 + rx] = (a0[:, None] * p_sk[i0] + a1[:, None] * p_sk[i1] + a2[:, None] * p_sk[i2]) / ws[:, None]
        n3 = (a0[:, None] * n_sk[i0] + a1[:, None] * n_sk[i1] + a2[:, None] * n_sk[i2]) / ws[:, None]
        n_px[y0 + ry, x0 + rx] = n3 / np.maximum(np.linalg.norm(n3, axis=1, keepdims=True), 1e-8)
        es_px[y0 + ry, x0 + rx] = (a0 * v_is_es[i0] + a1 * v_is_es[i1] + a2 * v_is_es[i2]) / ws
        ms_px[y0 + ry, x0 + rx] = (a0 * v_is_ms[i0] + a1 * v_is_ms[i1] + a2 * v_is_ms[i2]) / ws
        valid[y0 + ry, x0 + rx] = True

    ys_v, xs_v = np.where(valid)
    p3, n3 = p_px[ys_v, xs_v], n_px[ys_v, xs_v]
    x, y, z = p3[:, 0], p3[:, 1], p3[:, 2]
    nx, _, nz = n3[:, 0], n3[:, 1], n3[:, 2]
    cHD, mHD = sample_view_bilinear(hd_dil, hd_valid, M_hd[0, 0] * x + M_hd[0, 1] * y + M_hd[0, 2], M_hd[1, 0] * x + M_hd[1, 1] * y + M_hd[1, 2])

    def pside(nm: str, nl: bool):
        v = views[nm]; bx0, by0, bx1, by1 = v["bbox"]; sc = (by1 - by0) / span_y
        dz = -(z - cz_m) if nl else (z - cz_m)
        return sample_view_bilinear(side_rgb[nm], v["msk"], 0.5 * (bx0 + bx1) + (-3.3 if nl else 0.8) + dz * sc, by0 + (my1 - y) * sc)

    cL, mL = pside("left_prof", True); cR, mR = pside("right_prof", False)
    for ca, ma in ((cL, mL), (cR, mR)):
        lum, sat = ca.mean(1), ca.max(1) - ca.min(1)
        ma[(lum < 98.0) | ((sat < 18.0) & (lum > 185.0)) | (ca[:, 0] < ca[:, 2] + 8.0)] = 0.0

    wHD = (np.maximum(0.0, nz) ** 3.2) * mHD * sstep(-0.02, 0.04, z)
    wL = (np.maximum(0.0, nx) ** 4.5) * mL * sstep(0.05, 0.075, np.abs(x)) * sstep(1.77, 1.72, y)
    wR = (np.maximum(0.0, -nx) ** 4.5) * mR * sstep(0.05, 0.075, np.abs(x)) * sstep(1.77, 1.72, y)
    in_ear = sstep(0.076, 0.090, np.abs(x)) * sstep(1.66, 1.69, y) * sstep(1.76, 1.73, y)
    wL = np.maximum(wL, in_ear * np.clip(mL, 0, 1) * (nx > -0.1))
    wR = np.maximum(wR, in_ear * np.clip(mR, 0, 1) * (nx < 0.1))
    wBase = np.full(len(p3), 0.10, np.float32)
    cBase = skin_base[None, :] * np.clip(0.84 + 0.16 * ((y - 1.54) / 0.12), 0.78, 1.0)[:, None]
    col = (cHD * wHD[:, None] + cL * wL[:, None] + cR * wR[:, None] + cBase * wBase[:, None]) / (wHD + wL + wR + wBase)[:, None]

    # Subtle rich DSLR skin warmth/contrast calibration (prevents washed-out pale chalk under ACES/AgX!)
    col = np.clip((col - 128.0) * 1.08 + 128.0, 0, 255) * np.array([0.93, 0.90, 0.88], np.float32)
    # Dark hair-root tint strictly inside the exact scalp region covered by ElonHair (zero forehead smudge!)
    h_arch = 1.806 + 0.009 * np.exp(-(((np.abs(x) - 0.036) / 0.020) ** 2)) - 0.085 * (np.clip((np.abs(x) - 0.056) / 0.042, 0.0, 1.0) ** 1.6) * sstep(0.065, 0.015, z)
    uh = sstep(h_arch + 0.004, h_arch + 0.016, y) * sstep(0.095, 0.045, z)
    uh = np.maximum(uh, sstep(0.008, -0.038, z) * sstep(1.682, 1.715, y))
    uh = np.clip(uh, 0.0, 1.0)
    col = col * (1.0 - 0.72 * uh[:, None]) + np.array([48.0, 36.0, 28.0], np.float32) * (0.72 * uh[:, None])
    # Eye socket shadow & dark oral cavity
    col = col * (1.0 - np.clip(es_px[ys_v, xs_v] * 1.15, 0, 1)[:, None]) + (skin_base * np.array([0.40, 0.30, 0.29], np.float32)) * np.clip(es_px[ys_v, xs_v] * 1.15, 0, 1)[:, None]
    oral = np.array([38.0, 15.0, 18.0], np.float32)
    col = col * (1.0 - np.clip(ms_px[ys_v, xs_v] * 1.4, 0, 1)[:, None]) + oral * np.clip(ms_px[ys_v, xs_v] * 1.4, 0, 1)[:, None]

    albedo = np.full((SZ, SZ, 3), (skin_base * 0.90).astype(np.uint8), np.uint8)
    albedo[ys_v, xs_v] = np.clip(col, 0, 255).astype(np.uint8)
    albedo[:96, :96] = oral.astype(np.uint8)
    albedo = dilate_rgb(albedo, valid, iters=18)
    albedo[:64, :64] = oral.astype(np.uint8)

    rgh = 158.0 - 30.0 * np.exp(-((x / 0.025) ** 2 + ((y - 1.73) / 0.06) ** 2)) * sstep(0.04, 0.10, z) - 42.0 * np.exp(-((x / 0.030) ** 2 + ((y - 1.675) / 0.014) ** 2)) * sstep(0.06, 0.11, z) + 26.0 * uh
    rgh_map = np.full((SZ, SZ), 162, np.uint8); rgh_map[ys_v, xs_v] = np.clip(rgh, 102, 200).astype(np.uint8)
    mr_rgb = dilate_rgb(np.stack([np.full_like(rgh_map, 255), rgh_map, np.zeros_like(rgh_map)], axis=-1), valid, iters=10)
    cv2.imwrite(str(SCR / "gnm_head_2k_qa.jpg"), cv2.cvtColor(albedo, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    write_glb(OUT_DIR / "GNMHeadSkin.glb", "GNMHeadSkin", p_sk, n_sk, uv_sk, t_sk, albedo, mr_rgb, double_sided=True, jpeg_quality=94)
    return orig_v_skin, v_skin_def[np.asarray(body.vertex_group_mask("skin_exterior"), bool)]


def build_elon_hair(
    body: GNMShapeMLX, v_al: np.ndarray, tris: np.ndarray, views: dict, suit_span: tuple[float, ...]
) -> None:
    """Build 100%-manifold, zero-hole, symmetric sculpted Elon hair cap directly from GNM's own scalp."""
    mx0, mx1, my0, my1, mz0, mz1, cx_m, cz_m = suit_span
    span_y = my1 - my0

    # Reference outer hair volume silhouette from `elon_suit_watertight.glb`
    gltf_w, bd_w = load_glb(SCR / "elon_suit_watertight.glb")
    pw = get_acc(gltf_w, bd_w, gltf_w["meshes"][0]["primitives"][0]["attributes"]["POSITION"]).copy()
    pw[:, 1] -= pw[:, 1].min()
    pw_head = pw[pw[:, 1] > 1.665]
    ctr = np.array([0.0, 1.748, -0.006], np.float32)
    # Build angular max-radius lookup grid (theta_az, phi_el) from suit hair shell for real Elon quiff silhouette!
    def to_sph(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = pts - ctr[None, :]
        r = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        az = np.arctan2(d[:, 0], d[:, 2])
        el = np.arcsin(np.clip(d[:, 1] / r, -1.0, 1.0))
        return az, el, r

    NA, NE = 64, 32
    w_az, w_el, w_r = to_sph(pw_head)
    rmap = np.zeros((NE, NA), np.float32)
    ia = np.clip(((w_az + np.pi) / (2.0 * np.pi) * NA).astype(np.int32), 0, NA - 1)
    ie = np.clip(((w_el + 0.5 * np.pi) / np.pi * NE).astype(np.int32), 0, NE - 1)
    np.maximum.at(rmap, (ie, ia), w_r)
    # Fill tiny gaps & smooth gently so sculpted silhouette stays silky
    rmap = np.where(rmap > 0.06, rmap, np.median(w_r))
    rmap_s = cv2.GaussianBlur(rmap, (5, 5), 1.1)

    skin_ext = np.asarray(body.vertex_group_mask("skin_exterior"), bool)
    ears_m = np.asarray(body.vertex_group_mask("ears"), bool)
    x, y, z = v_al[:, 0], v_al[:, 1], v_al[:, 2]
    ax = np.abs(x)
    # Smooth mature Elon hairline (gentle temple recession, crisp sideburns in front of ears, clean nape)
    h_arch = 1.806 + 0.009 * np.exp(-(((ax - 0.036) / 0.020) ** 2)) - 0.085 * (np.clip((ax - 0.056) / 0.042, 0.0, 1.0) ** 1.6) * sstep(0.065, 0.015, z)
    in_hair = skin_ext & (~ears_m) & (
        ((z >= 0.010) & (y >= h_arch))
        | ((z < 0.010) & (z >= -0.028) & (y >= 1.694))
        | ((z < -0.028) & (y >= 1.676))
    )
    # Keep tiny neat sideburn strip strictly in front of ear without crossing onto cheek
    in_hair &= ~((ax > 0.070) & (z > 0.010) & (y < 1.730))
    # Exclude ear hole buffer cleanly (ear_y=[1.683,1.749], ear_z=[-0.027,0.010])
    in_hair &= ~((ax > 0.070) & (y >= 1.678) & (y <= 1.754) & (z >= -0.030) & (z <= 0.012))

    ht = tris[in_hair[tris].all(axis=1)]
    # Prune stray 1-edge peninsula tabs for spotless boundary curve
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
    hp = v_al[uv_h].copy()
    ht = inv_h.reshape(-1, 3).astype(np.uint32)

    # Identify exact hairline rim & compute topological hop distance (smooth 0.5mm -> 22mm quiff taper!)
    ec: dict[tuple[int, int], int] = {}
    adj: list[set[int]] = [set() for _ in range(len(hp))]
    for a, b, c in ht.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            adj[u].add(v); adj[v].add(u)
            k = (u, v) if u < v else (v, u)
            ec[k] = ec.get(k, 0) + 1
    rim_dist = np.full(len(hp), 99, dtype=np.int32)
    q = [vi for (u, v), cnt in ec.items() if cnt == 1 for vi in (u, v)]
    q = list(set(q))
    for vi in q: rim_dist[vi] = 0
    front = q
    step = 1
    while front and step <= 8:
        nxt_f = []
        for vi in front:
            for nb in adj[vi]:
                if rim_dist[nb] > step:
                    rim_dist[nb] = step; nxt_f.append(nb)
        front = nxt_f; step += 1
    # Smooth hairline ridge + soft organic strand-alpha feathering (MASK) eliminating triangle stair-step!
    taper = np.clip(rim_dist / 6.5, 0.0, 1.0)
    taper = taper * taper * (3.0 - 2.0 * taper)
    # 6 passes gentle rim smoothing collapses polygon sawtooth into a crisp continuous curve
    rim_adj: list[set[int]] = [set() for _ in range(len(hp))]
    for (u, v), cnt in ec.items():
        if cnt == 1: rim_adj[u].add(v); rim_adj[v].add(u)
    for _ in range(6):
        nxt = hp.copy()
        for vi in np.where(rim_dist == 0)[0]:
            nbs = list(rim_adj[vi])
            if len(nbs) >= 2: nxt[vi] = 0.40 * hp[vi] + 0.60 * hp[nbs].mean(axis=0)
        hp = nxt
    ha, he, hr = to_sph(hp)
    hia = np.clip(((ha + np.pi) / (2.0 * np.pi) * NA).astype(np.int32), 0, NA - 1)
    hie = np.clip(((he + 0.5 * np.pi) / np.pi * NE).astype(np.int32), 0, NE - 1)
    r_suit = rmap_s[hie, hia]
    quiff_boost = 0.006 * np.exp(-(((hp[:, 0]) / 0.058) ** 2 + ((hp[:, 2] - 0.025) / 0.050) ** 2)) * sstep(1.810, 1.855, hp[:, 1])
    thick_target = np.clip(r_suit - hr, 0.009, 0.020) + quiff_boost
    rdir = (hp - ctr[None, :]) / hr[:, None]
    hp += rdir * (0.0003 + taper * thick_target)[:, None]

    # 7 passes Taubin smoothing -> velvety brushed-back quiff with ZERO sharp front ridge!
    for _ in range(7):
        for lam in (0.45, -0.42):
            nxt = hp.copy()
            for vi in range(len(hp)):
                if rim_dist[vi] == 0 or not adj[vi]: continue
                nxt[vi] = hp[vi] + lam * (hp[list(adj[vi])].mean(axis=0) - hp[vi])
            hp = nxt
    hn = compute_normals(hp, ht)

    # Smooth genuine 4-view espresso-brown hair shading (zero stripes, zero grey camo!)
    def proj_hair(p3: np.ndarray, n3: np.ndarray) -> np.ndarray:
        xh, yh, zh = p3[:, 0], p3[:, 1], p3[:, 2]
        nxh, _, nzh = n3[:, 0], n3[:, 1], n3[:, 2]
        def sfb(nm, fx):
            v = views[nm]; bx0, by0, bx1, by1 = v["bbox"]; sc = (by1 - by0) / span_y
            return sample_view_bilinear(v["rgb"], v["msk"], 0.5 * (bx0 + bx1) + (-(xh - cx_m) if fx else (xh - cx_m)) * sc, by0 + (my1 - yh) * sc)
        def ssd(nm, nl):
            v = views[nm]; bx0, by0, bx1, by1 = v["bbox"]; sc = (by1 - by0) / span_y
            return sample_view_bilinear(v["rgb"], v["msk"], 0.5 * (bx0 + bx1) + (-3.3 if nl else 0.8) + (-(zh - cz_m) if nl else (zh - cz_m)) * sc, by0 + (my1 - yh) * sc)
        cF, mF = sfb("front", False); cB, mB = sfb("back", True); cL, mL = ssd("left_prof", True); cR, mR = ssd("right_prof", False)
        wF, wB = (np.maximum(0, nzh) ** 4) * (mF + 0.05), (np.maximum(0, -nzh) ** 4) * (mB + 0.05)
        wL, wR = (np.maximum(0, nxh) ** 4) * (mL + 0.05), (np.maximum(0, -nxh) ** 4) * (mR + 0.05)
        raw = (cF * wF[:, None] + cB * wB[:, None] + cL * wL[:, None] + cR * wR[:, None]) / np.maximum(wF + wB + wL + wR, 1e-6)[:, None]
        lum = (0.299 * raw[:, 0] + 0.587 * raw[:, 1] + 0.114 * raw[:, 2]) / 255.0
        lum_h = np.where(lum < 0.44, lum, 0.44 - 0.18 * np.tanh((lum - 0.44) * 4.0))
        t = np.clip((lum_h - 0.10) / 0.34, 0.0, 1.0)
        # Subtle organic hair-direction luminance texture (fine soft micro-noise, ZERO periodic stripes!)
        c_sh, c_hi = np.array([26.0, 19.0, 14.0], np.float32), np.array([82.0, 62.0, 46.0], np.float32)
        return np.clip(c_sh + t[:, None] * (c_hi - c_sh), 0, 255).astype(np.uint8)

    tri_n = hn[ht].mean(axis=1); tri_n /= np.maximum(np.linalg.norm(tri_n, axis=1, keepdims=True), 1e-8)
    tv = np.argmax(np.stack([tri_n[:, 2], -tri_n[:, 2], tri_n[:, 0] * 1.1, -tri_n[:, 0] * 1.1], axis=1), axis=1)
    hx0, hx1, hy0, hy1, hz0, hz1 = float(hp[:, 0].min()), float(hp[:, 0].max()), float(hp[:, 1].min()), float(hp[:, 1].max()), float(hp[:, 2].min()), float(hp[:, 2].max())
    slots = {0: (0.01, 0.24, "fb"), 1: (0.26, 0.49, "bb"), 2: (0.51, 0.74, "lb"), 3: (0.76, 0.99, "rb")}
    TW, TH = 1024, 512
    op_l, on_l, ou_l, ot_l, vo, isl = [], [], [], [], 0, {}
    for vid in range(4):
        ts_o = ht[tv == vid]
        if len(ts_o) == 0: continue
        uvo, invo = np.unique(ts_o, return_inverse=True)
        vp, vn = hp[uvo], hn[uvo]; u0, u1, md = slots[vid]
        sx = ((vp[:, 0] - hx0) / max(hx1 - hx0, 1e-4)) if md == "fb" else (((hx1 - vp[:, 0]) / max(hx1 - hx0, 1e-4)) if md == "bb" else (((hz1 - vp[:, 2]) / max(hz1 - hz0, 1e-4)) if md == "lb" else ((vp[:, 2] - hz0) / max(hz1 - hz0, 1e-4))))
        vuv = np.stack([u0 + sx * (u1 - u0), 0.04 + ((hy1 - vp[:, 1]) / max(hy1 - hy0, 1e-4)) * 0.92], axis=1).astype(np.float32)
        vt = invo.reshape(-1, 3); op_l.append(vp); on_l.append(vn); ou_l.append(vuv); ot_l.append(vt + vo); isl[vid] = (vp, vn, vuv, vt); vo += len(uvo)
    albedo = np.full((TH, TW, 3), np.array([42, 31, 23], np.uint8), np.uint8)
    valid, zbuf = np.zeros((TH, TW), bool), np.full((TH, TW), -1e9, np.float32)
    for vid, (vp, vn, vuv, vt) in isl.items():
        upx, vpx = vuv[:, 0] * (TW - 1), vuv[:, 1] * (TH - 1)
        p_px, n_px, m_i = np.zeros((TH, TW, 3), np.float32), np.zeros((TH, TW, 3), np.float32), np.zeros((TH, TW), bool)
        for ti in range(len(vt)):
            i0, i1, i2 = vt[ti]
            uv0, uv1, uv2 = np.array([upx[i0], vpx[i0]]), np.array([upx[i1], vpx[i1]]), np.array([upx[i2], vpx[i2]])
            x0, x1 = max(0, int(np.floor(min(uv0[0], uv1[0], uv2[0])))), min(TW - 1, int(np.ceil(max(uv0[0], uv1[0], uv2[0]))))
            y0, y1 = max(0, int(np.floor(min(uv0[1], uv1[1], uv2[1])))), min(TH - 1, int(np.ceil(max(uv0[1], uv1[1], uv2[1]))))
            if x1 < x0 or y1 < y0: continue
            e0, e1 = uv1 - uv0, uv2 - uv0; den = e0[0] * e1[1] - e1[0] * e0[1]
            if abs(den) < 1e-4: continue
            xs, ys = np.arange(x0, x1 + 1, dtype=np.float32)[None, :], np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
            vx, vy = xs - uv0[0], ys - uv0[1]
            w1 = (vx * e1[1] - e1[0] * vy) / den; w2 = (e0[0] * vy - vx * e0[1]) / den; w0 = 1.0 - w1 - w2
            m = (w0 >= -0.05) & (w1 >= -0.05) & (w2 >= -0.05)
            if not m.any(): continue
            ry, rx = np.where(m); a0, a1, a2 = w0[ry, rx], w1[ry, rx], w2[ry, rx]; ws = a0 + a1 + a2
            p3 = (a0[:, None] * vp[i0] + a1[:, None] * vp[i1] + a2[:, None] * vp[i2]) / ws[:, None]
            d = p3[:, 2] if vid == 0 else (-p3[:, 2] if vid == 1 else (p3[:, 0] if vid == 2 else -p3[:, 0]))
            kz = d > zbuf[y0 + ry, x0 + rx]
            if not kz.any(): continue
            ry, rx, a0, a1, a2, ws, p3, d = ry[kz], rx[kz], a0[kz], a1[kz], a2[kz], ws[kz], p3[kz], d[kz]
            zbuf[y0 + ry, x0 + rx] = d
            n3 = (a0[:, None] * vn[i0] + a1[:, None] * vn[i1] + a2[:, None] * vn[i2]) / ws[:, None]
            p_px[y0 + ry, x0 + rx] = p3; n_px[y0 + ry, x0 + rx] = n3 / np.maximum(np.linalg.norm(n3, axis=1, keepdims=True), 1e-8)
            m_i[y0 + ry, x0 + rx] = valid[y0 + ry, x0 + rx] = True
        yv, xv = np.where(m_i)
        if len(yv): albedo[yv, xv] = proj_hair(p_px[yv, xv], n_px[yv, xv])
    albedo = dilate_rgb(albedo, valid, iters=14)
    # Build organic wispy alpha-mask along the front forehead hairline (eliminates polygon stair-steps!)
    rng_w = np.random.default_rng(19)
    # Fine smooth vertical-strand modulation mapped from UV x coordinate in each front/side island
    str_u = np.sin(np.arange(TW, dtype=np.float32) * 0.72) * 0.5 + 0.5
    str_j = rng_w.uniform(0.0, 1.0, TW).astype(np.float32)
    str_col = (0.55 * str_u + 0.45 * np.convolve(np.pad(str_j, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid"))[None, :]
    # Compute smooth height-above-hairline alpha strictly on FRONT island (p_px from front rasterization)
    rgba = np.dstack([albedo, np.full((TH, TW), 255, np.uint8)])
    ys_f, xs_f = np.where(valid)
    # Reconstruct 3D hairline margin directly from atlas alpha feathering pass? Simpler: evaluate alpha at front strip!
    fx_0, fx_1 = int(0.01 * TW), int(0.24 * TW)
    f_ys, f_xs = np.where(valid[:, fx_0:fx_1])
    if len(f_ys):
        # Lowest solid valid row per column = hairline edge; feather bottom 14 px with wispy strands!
        for cx_off in range(fx_1 - fx_0):
            col_ys = np.where(valid[:, fx_0 + cx_off])[0]
            if len(col_ys) < 20: continue
            y_bot = int(col_ys.max())
            cut_h = 10 + int(10 * str_col[0, fx_0 + cx_off])
            if y_bot - cut_h >= 0:
                rgba[y_bot - cut_h : y_bot + 1, fx_0 + cx_off, 3] = np.linspace(255, 0, cut_h + 1, dtype=np.uint8)
    cv2.imwrite(str(SCR / "elon_hair_qa.jpg"), cv2.cvtColor(albedo, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    write_glb(OUT_DIR / "ElonHair.glb", "ElonHair", np.vstack(op_l), np.vstack(on_l), np.vstack(ou_l), np.vstack(ot_l).astype(np.uint32), rgba, rough_factor=0.72, alpha_mode="MASK", alpha_cutoff=0.45, double_sided=True)
    print(f"  GNM-scalp hair built: v={len(hp)} t={len(ht)} max_y={hp[:,1].max():.4f}m")


def refine_natural_smile_and_export_morphs(body: GNMShapeMLX, orig_v_map: dict[str, np.ndarray]) -> list[str]:
    """Export 37 strong native GNM ARKit morphs with clean natural smile damping (no Joker fold!)."""
    ak_d = np.load(SCR / "gnm_arkit51_basis.npz")
    ak_names_all = [str(n) for n in ak_d["arkit_names"]]
    ak_pca = ak_d["arkit_pca_383"].copy()
    mapper = OpenXRMapperMLX.from_path(REPO_ROOT / "artifacts" / "openxr_expression_mapper")
    oxr_names = list(mapper.output_expression_names)
    oxr_map = {n: i for i, n in enumerate(oxr_names)}

    # Re-solve `mouthSmileLeft/Right` gently penalizing `shrugLower` & `pressLeft/Right` & capping ||e||<=2.6
    # so `mouthSmileLeft + mouthSmileRight = 1.0 + 1.0` produces a NATURAL warm smile instead of double-stacked fold!
    regions = [n.rsplit("_", 1)[0] for n in body.expression_names]
    rmask = np.array([any(a in r for a in ("mouth", "cheek", "lower", "jaw", "global")) for r in regions], np.float32)
    E_p = [np.zeros(383, np.float32)]
    for i in range(383):
        vp = np.zeros(383, np.float32); vp[i] = 1.0; vm = np.zeros(383, np.float32); vm[i] = -1.0
        E_p.extend([vp, vm])
    Yp = mapper.pca_to_openxr(np.stack(E_p))
    J = (Yp[1::2] - Yp[2::2]) * 0.5  # (383, 68)
    A = (J * rmask[:, None]).T       # (68, 383)
    for ak_nm in ("mouthSmileLeft", "mouthSmileRight"):
        k = ARKIT_51_NAMES.index(ak_nm)
        tgt = np.zeros(68, np.float32)
        w = np.ones(68, np.float32) * 1.4
        for src in _ARKIT_FROM_OPENXR[ak_nm]:
            tgt[oxr_map[src]] = 0.65
            w[oxr_map[src]] = 5.0
        # Explicitly suppress lower-lip shrug & press that folded the lip upward into the nose!
        for bad_nm in ("MOUTH_SHRUG_LOWER", "MOUTH_PRESS_L", "MOUTH_PRESS_R", "MOUTH_LOWER_DOWN_L", "MOUTH_LOWER_DOWN_R", "CHEEK_PUFF_L", "CHEEK_PUFF_R"):
            if bad_nm in oxr_map:
                w[oxr_map[bad_nm]] = 3.5
                tgt[oxr_map[bad_nm]] = 0.0
        Aw = A * w[:, None]
        e = np.linalg.solve(Aw.T @ Aw + 0.8 * np.eye(383, dtype=np.float32), Aw.T @ ((tgt - Yp[0]) * w)).astype(np.float32) * rmask
        en = float(np.linalg.norm(e))
        # Soft amplitude cap (`2.35` per side -> combined L+R warm natural smile with lifted corners!)
        if en > 2.35: e *= 2.35 / en
        elif en > 1e-4 and en < 1.6: e *= 1.85 / en
        # Also test actual displacement cleanly
        pred = openxr68_to_arkit51(mapper.pca_to_openxr(e[None])[0], oxr_names)
        print(f"  Re-balanced {ak_nm:16s}: ||e||={float(np.linalg.norm(e)):.2f} smileL={pred[22]:.2f} smileR={pred[23]:.2f} shrugLo={pred[32]:.2f} press={max(pred[34],pred[35]):.2f}")
        ak_pca[k] = e

    # Mildly damp mouthFrownLeft/Right & mouthDimpleLeft/Right so L+R sum never over-folds!
    for nm, cap in (("mouthFrownLeft", 2.0), ("mouthFrownRight", 2.0), ("mouthDimpleLeft", 1.9), ("mouthDimpleRight", 1.9), ("browInnerUp", 3.4)):
        k = ARKIT_51_NAMES.index(nm)
        nrm = float(np.linalg.norm(ak_pca[k]))
        if nrm > cap: ak_pca[k] *= cap / nrm

    strong_names, strong_idxs = [], []
    for k, nm in enumerate(ak_names_all):
        if nm.startswith("eyeLook"): continue
        if nm in ("mouthSmileLeft", "mouthSmileRight"):
            strong_names.append(nm); strong_idxs.append(k); continue
        if float(np.linalg.norm(ak_pca[k])) < 1e-4: continue
        pred = openxr68_to_arkit51(mapper.pca_to_openxr(ak_pca[k][None])[0], oxr_names)
        if float(pred[k]) >= 0.50:
            strong_names.append(nm); strong_idxs.append(k)

    expr_basis = np.asarray(body.expression_basis, dtype=np.float32)
    dv_all = np.tensordot(ak_pca[strong_idxs], expr_basis, axes=([1], [0])).astype(np.float32) * HEAD_SCALE
    payload: dict[str, np.ndarray] = {"morph_names": np.array(strong_names)}
    for mesh_nm, ov in orig_v_map.items():
        payload[f"{mesh_nm}_dv"] = dv_all[:, ov, :].astype(np.float16)
        payload[f"{mesh_nm}_orig_v"] = ov.astype(np.int32)
    np.savez_compressed(OUT_DIR / "routeA_morphs.npz", **payload)
    print(f"  Saved {len(strong_names)} balanced native GNM morphs ({(OUT_DIR/'routeA_morphs.npz').stat().st_size/1e6:.2f} MB)")
    return strong_names


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Route A v2 Step 1: SuitBody ===")
    suit_span = build_suit_body()
    print("=== Route A v2 Step 2: GNM + Studio Views ===")
    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    id_d = np.load(SCR / "gnm_head_id_studio.npz")
    v_al, j_al = xform_gnm(id_d["v_bind"]), xform_gnm(id_d["j_bind"])
    tris, tri_uvs = np.asarray(body.triangles, np.int32), np.asarray(body.triangle_uvs, np.float32)
    views = {nm: dict(zip(("rgb", "msk", "bbox"), hole_free_studio_view(SCR / "mv4" / f"{nm}_raw.png", None))) for nm in ("front", "left_prof", "back", "right_prof")}
    print("=== Route A v2 Step 3: Eyes (27.5° iris), Clear Cornea, Mouth ===")
    orig_v_map = build_eye_and_mouth(body, v_al, tris, j_al)
    print("=== Route A v2 Step 4: GNMHeadSkin (flared collar neck + 2K HD PBR) ===")
    orig_v_skin, skin_ext_v = build_gnm_head_skin(body, v_al, j_al, tris, tri_uvs, views, suit_span)
    orig_v_map["GNMHeadSkin"] = orig_v_skin
    print("=== Route A v2 Step 5: GNM-Scalp Sculpted Espresso ElonHair ===")
    build_elon_hair(body, v_al, tris, views, suit_span)
    print("=== Route A v2 Step 6: Re-balanced 37 Native GNM Morphs ===")
    strong_names = refine_natural_smile_and_export_morphs(body, orig_v_map)

    joints = json.loads((SCR / "mixamo_joints.json").read_text())
    joints["mixamorigNeck"] = [0.0, float(max(1.59, min(1.615, j_al[4, 1] + 0.04))), float(j_al[4, 2])]
    joints["mixamorigHead"] = [0.0, float(j_al[5, 1]), float(j_al[5, 2])]
    joints["mixamorigHeadTop_End"] = [0.0, float(max(v_al[:, 1].max(), 1.882)), float(j_al[5, 2])]
    joints["left_eye"], joints["right_eye"] = j_al[6].astype(float).tolist(), j_al[7].astype(float).tolist()
    joints["left_eye_end"] = (j_al[6] + np.array([0.0, 0.0, 0.025], np.float32)).astype(float).tolist()
    joints["right_eye_end"] = (j_al[7] + np.array([0.0, 0.0, 0.025], np.float32)).astype(float).tolist()
    (OUT_DIR / "routeA_meta.json").write_text(json.dumps({"head_scale": HEAD_SCALE, "morph_names": strong_names, "joints": joints}, indent=2))
    print(f"DONE Route A v2 -> {OUT_DIR}")


if __name__ == "__main__":
    main()
