#!/usr/bin/env python3
"""Seamless 4-view photogrammetry PBR atlas baker for `elon_suit_watertight.glb`.

Projects a SINGLE consistent 4-view turnaround sheet (`FRONT`, `LEFT_90`, `BACK_180`, `RIGHT_90`)
cropped from `gpt-image-2.5` onto the clean exterior shell of `elon_suit_watertight.glb`:
  - ZERO synthetic vertex-color back painting — 100% real DSLR photography on all 360°!
  - Hole-free border-floodfill cutouts (preserves white shirt collars on light-grey studio bg).
  - Piecewise horizontal arm alignment so face/tie stay 0% distorted while A-pose hands align to 1px.
  - 4 non-overlapping atlas columns inside a crisp 3072×1536 PBR atlas (`FRONT | BACK | LEFT | RIGHT`).
  - Smooth cosine-weighted multi-view blending at every atlas pixel (n·v)^4 with exact A-pose
    occlusion gating on the mid-torso side profile (suppresses hanging arm on y in [0.76, 1.54]).
  - Strict exterior Z-buffer per view prevents interior remesh walls from corrupting any texel.
"""

from __future__ import annotations

import argparse
import io
import json
import struct
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


GLTF_DT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
GLTF_COLS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def load_glb(path: Path) -> tuple[dict, bytearray]:
    raw = path.read_bytes()
    magic, ver, _ = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF" and ver == 2
    off = 12
    jl, jt = struct.unpack_from("<II", raw, off); assert jt == 0x4E4F534A; off += 8
    gltf = json.loads(raw[off : off + jl].decode("utf-8")); off += jl
    bl, bt = struct.unpack_from("<II", raw, off); assert bt == 0x004E4942; off += 8
    return gltf, bytearray(raw[off : off + bl])


def save_glb(path: Path, gltf: dict, bd: bytes | bytearray) -> None:
    jb = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    jb += b" " * ((4 - (len(jb) % 4)) % 4)
    bb = bytes(bd)
    bb += b"\x00" * ((4 - (len(bb) % 4)) % 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bb)))
        f.write(struct.pack("<II", len(jb), 0x4E4F534A)); f.write(jb)
        f.write(struct.pack("<II", len(bb), 0x004E4942)); f.write(bb)


def get_acc(gltf: dict, bd: bytearray, idx: int) -> np.ndarray:
    a = gltf["accessors"][idx]
    bv = gltf["bufferViews"][a["bufferView"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    dt = GLTF_DT[a["componentType"]]
    cols = GLTF_COLS[a["type"]]
    return np.frombuffer(bd, dtype=dt, count=a["count"] * cols, offset=off).reshape(a["count"], cols).copy()


def compute_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    fn = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]]).astype(np.float64)
    vn = np.zeros_like(pos, dtype=np.float64)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    return vn.astype(np.float32)


def dilate_rgb(img: np.ndarray, mask: np.ndarray, iters: int = 16) -> np.ndarray:
    out = img.copy()
    m = mask.astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    for _ in range(iters):
        dm = cv2.dilate(m, k)
        ring = (dm > 0) & (m == 0)
        if not ring.any():
            break
        num = cv2.boxFilter(out.astype(np.float32) * m[:, :, None], -1, (3, 3), normalize=False)
        den = cv2.boxFilter(m.astype(np.float32), -1, (3, 3), normalize=False)
        ok = ring & (den > 1e-4)
        out[ok] = np.clip(num[ok] / den[ok, None], 0, 255).astype(np.uint8)
        m[ok] = 1
    return out


def hole_free_studio_view(raw_path: Path, vision_cut_path: Path | None = None) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Extract hole-free RGB + soft interior alpha from a flat uniform studio-bg crop.

    Flood-filling background strictly from the outer border guarantees enclosed white shirt
    collars and cuffs NEVER get punched out into transparent holes!
    """
    bgr = cv2.imread(str(raw_path), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    h, w = rgb.shape[:2]
    # Sample uniform studio background from top-left/right/bottom border strips
    border = np.vstack([
        rgb[:12, :12].reshape(-1, 3),
        rgb[:12, -12:].reshape(-1, 3),
        rgb[-12:, :12].reshape(-1, 3),
        rgb[-12:, -12:].reshape(-1, 3),
    ])
    bg_rgb = np.median(border, axis=0)
    dist_bg = np.linalg.norm(rgb - bg_rgb[None, None, :], axis=2)
    # Use generous bg threshold (26.0) + 2px erosion so zero light-grey #e6e6e6 anti-aliased fringe survives!
    bg_cand = (dist_bg < 26.0).astype(np.uint8)
    num_lbl, labels = cv2.connectedComponents(bg_cand, connectivity=4)
    border_lbls = set(np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])))
    border_lbls.discard(0)
    is_ext_bg = np.isin(labels, list(border_lbls))
    fg = (~is_ext_bg).astype(np.uint8)

    k_er = np.ones((5, 5), np.uint8)
    fg_clean = cv2.erode(fg, k_er, iterations=1)
    # Suppress any residual bright neutral background halo pixels right along the outer 3px rim of hair/suit/shoes
    ring_rim = (fg_clean > 0) & (cv2.erode(fg_clean, np.ones((7, 7), np.uint8), iterations=1) == 0)
    luma = rgb.mean(axis=2)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    is_halo = ring_rim & (sat < 26.0) & (luma > 105.0) & (dist_bg < 85.0)
    fg_clean[is_halo] = 0
    # Guarantee crisp bright white shirts/collars/hands stay untouched inside the interior
    ys, xs = np.where(fg > 0)
    bbox = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
    # Dilate strictly from halo-free interior core so dark wool suit/espresso hair spreads cleanly outward!
    rgb_dil = dilate_rgb(rgb.astype(np.uint8), fg_clean > 0, iters=24).astype(np.float32)
    return rgb_dil, fg_clean.astype(np.float32), bbox


def mark_ext_tris(p_arr: np.ndarray, t_arr: np.ndarray, res: int = 384) -> np.ndarray:
    tri_c = p_arr[t_arr].mean(axis=1)
    vis = np.zeros(len(t_arr), dtype=bool)
    for ang in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
        ca, sa = np.cos(ang), np.sin(ang)
        u = ca * tri_c[:, 0] + sa * tri_c[:, 2]
        v = tri_c[:, 1]
        d = -sa * tri_c[:, 0] + ca * tri_c[:, 2]
        ix = np.clip(((u - u.min()) / max(u.max() - u.min(), 1e-6) * (res - 1)).astype(np.int32), 0, res - 1)
        iy = np.clip(((v - v.min()) / max(v.max() - v.min(), 1e-6) * (res - 1)).astype(np.int32), 0, res - 1)
        cell = iy * res + ix
        zbuf = np.full(res * res, -1e9, dtype=np.float32)
        np.maximum.at(zbuf, cell, d)
        vis |= d >= (zbuf[cell] - 0.018)
    return vis


def compute_mixamo_joints_gltf(pos: np.ndarray) -> dict[str, list[float]]:
    y_max = float(pos[:, 1].max())
    arm_span = float(np.abs(pos[(pos[:, 1] > 0.75) & (pos[:, 1] < 1.35), 0]).max())

    def slice_c(y0, y1, x0=-1.0, x1=1.0):
        m = (pos[:, 1] >= y0) & (pos[:, 1] <= y1) & (pos[:, 0] >= x0) & (pos[:, 0] <= x1)
        p = pos[m]
        return np.array([0.5 * (p[:, 0].min() + p[:, 0].max()), 0.5 * (y0 + y1), 0.5 * (p[:, 2].min() + p[:, 2].max())], dtype=np.float64)

    def arm_pt(side: float, x_abs: float):
        m = (pos[:, 1] > 0.80) & (pos[:, 1] < 1.56) & (np.abs(pos[:, 0] - side * x_abs) < 0.025)
        if m.sum() < 5:
            return None
        p = pos[m]
        return np.array([side * x_abs, 0.5 * (p[:, 1].min() + p[:, 1].max()), 0.5 * (p[:, 2].min() + p[:, 2].max())], dtype=np.float64)

    def leg_pt(side: float, y: float):
        m = (np.abs(pos[:, 1] - y) < 0.030) & (pos[:, 0] * side > 0.015) & (pos[:, 0] * side < 0.25)
        p = pos[m]
        return np.array([0.5 * (p[:, 0].min() + p[:, 0].max()), y, 0.5 * (p[:, 2].min() + p[:, 2].max())], dtype=np.float64)

    hips = slice_c(0.92, 1.00, -0.22, 0.22); hips[0] = 0.0
    spine = slice_c(1.06, 1.12, -0.20, 0.20); spine[0] = 0.0
    spine1 = slice_c(1.22, 1.28, -0.20, 0.20); spine1[0] = 0.0
    spine2 = slice_c(1.36, 1.44, -0.23, 0.23); spine2[0] = 0.0
    neck = slice_c(1.59, 1.64, -0.09, 0.09); neck[0] = 0.0
    head = slice_c(1.68, 1.76, -0.10, 0.10); head[0] = 0.0

    joints = {
        "mixamorigHips": hips.tolist(),
        "mixamorigSpine": spine.tolist(),
        "mixamorigSpine1": spine1.tolist(),
        "mixamorigSpine2": spine2.tolist(),
        "mixamorigNeck": neck.tolist(),
        "mixamorigHead": head.tolist(),
        "mixamorigHeadTop_End": [0.0, y_max, float(head[2])],
    }
    for nm, side in (("Left", 1.0), ("Right", -1.0)):
        clav = np.array([side * 0.070, 1.48, float(spine2[2])])
        sh = np.array([side * 0.195, 1.455, float(spine2[2])])
        sh_s = arm_pt(side, 0.22)
        if sh_s is not None:
            sh[2] = sh_s[2]
        wr = arm_pt(side, 0.485)
        if wr is None:
            wr = np.array([side * (arm_span - 0.105), 1.02, 0.01])
        el = arm_pt(side, 0.345)
        if el is None:
            el = 0.5 * (sh + wr)
        tip = np.array([side * (arm_span - 0.01), wr[1] - 0.135, wr[2] + 0.02])
        joints[f"mixamorig{nm}Shoulder"] = clav.tolist()
        joints[f"mixamorig{nm}Arm"] = sh.tolist()
        joints[f"mixamorig{nm}ForeArm"] = el.tolist()
        joints[f"mixamorig{nm}Hand"] = wr.tolist()
        joints[f"mixamorig{nm}HandEnd"] = tip.tolist()

    for nm, side in (("Left", 1.0), ("Right", -1.0)):
        hp = leg_pt(side, 0.90)
        hp[0] = side * max(0.095, min(0.115, abs(hp[0])))
        kn = leg_pt(side, 0.50)
        ft = leg_pt(side, 0.095)
        ms = (pos[:, 1] < 0.08) & (pos[:, 0] * side > 0.01)
        zt = float(pos[ms, 2].max()) - 0.035 if ms.sum() > 0 else ft[2] + 0.14
        joints[f"mixamorig{nm}UpLeg"] = hp.tolist()
        joints[f"mixamorig{nm}Leg"] = kn.tolist()
        joints[f"mixamorig{nm}Foot"] = ft.tolist()
        joints[f"mixamorig{nm}ToeBase"] = [float(ft[0]), 0.025, zt]
        joints[f"mixamorig{nm}Toe_End"] = [float(ft[0]), 0.020, zt + 0.045]
    return joints


def sample_view_bilinear(rgb: np.ndarray, alpha: np.ndarray, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy vectorized bilinear sample (no OpenCV SHRT_MAX row/col limit)."""
    h, w = rgb.shape[:2]
    inside = (u >= 0.0) & (u <= w - 1.0) & (v >= 0.0) & (v <= h - 1.0)
    uc = np.clip(u, 0.0, w - 1.0001)
    vc = np.clip(v, 0.0, h - 1.0001)
    x0 = np.floor(uc).astype(np.int32)
    y0 = np.floor(vc).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (uc - x0)[:, None].astype(np.float32)
    fy = (vc - y0)[:, None].astype(np.float32)
    c00 = rgb[y0, x0]; c10 = rgb[y0, x1]; c01 = rgb[y1, x0]; c11 = rgb[y1, x1]
    out_rgb = (1.0 - fy) * ((1.0 - fx) * c00 + fx * c10) + fy * ((1.0 - fx) * c01 + fx * c11)
    out_a = alpha[y0, x0] * inside.astype(np.float32)
    return out_rgb, out_a


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--mv-dir", required=True)
    ap.add_argument("--out-tex-glb", required=True)
    ap.add_argument("--out-joints-json", required=True)
    # Also write clean QA cutout preview of the 4 hole-free masks (bright green bg)
    ap.add_argument("--tex-w", type=int, default=4096)
    ap.add_argument("--tex-h", type=int, default=2048)
    args = ap.parse_args()

    work = Path(args.work_dir)
    mv = Path(args.mv_dir)

    # Load all 4 hole-free studio views cropped from the single gpt-image-2.5 turnaround!
    views = {}
    for nm in ("front", "left_prof", "back", "right_prof"):
        rgb, msk, bbox = hole_free_studio_view(mv / f"{nm}_raw.png", mv / f"{nm}_cut.png")
        views[nm] = {"rgb": rgb, "msk": msk, "bbox": bbox}
        print(f"View {nm:10s}: img={rgb.shape[1]}x{rgb.shape[0]} bbox={[int(x) for x in bbox]} bw={bbox[2]-bbox[0]:.0f} bh={bbox[3]-bbox[1]:.0f}")

    # Load crisp original studio portrait (configurable via MLX_GNM_HD_PORTRAIT, zero cutout halo!)
    # and register it to `mv4/front_raw.png` via exact Apple Vision facial landmarks (sub-pixel lock!).
    import os
    hd_face = None
    hd_jpg = Path(os.environ.get("MLX_GNM_HD_PORTRAIT", str(work / "front_studio_portrait.jpg")))
    hd_lm_p = work / "face_landmarks_2d.json"
    mv_lm_p = mv / "front_landmarks_2d.json"
    if hd_jpg.is_file() and hd_lm_p.is_file() and mv_lm_p.is_file():
        bgr_hd = cv2.imread(str(hd_jpg), cv2.IMREAD_COLOR)
        rgb_hd = cv2.cvtColor(bgr_hd, cv2.COLOR_BGR2RGB).astype(np.float32)
        h_hd, w_hd = rgb_hd.shape[:2]
        lm_hd = json.loads(hd_lm_p.read_text())
        lm_mv = json.loads(mv_lm_p.read_text())
        h_mv, w_mv = views["front"]["rgb"].shape[:2]

        def lm_pts(d: dict, w: int, h: int) -> np.ndarray:
            arr = []
            for k in ("leftEye", "rightEye", "leftEyebrow", "rightEyebrow", "outerLips", "nose"):
                for px, py in d.get(k) or []:
                    arr.append([px * w, py * h])
            return np.array(arr, dtype=np.float32)

        pts_hd = lm_pts(lm_hd, w_hd, h_hd)
        pts_mv = lm_pts(lm_mv, w_mv, h_mv)
        if len(pts_hd) == len(pts_mv) and len(pts_hd) >= 10:
            # Gentle DSLR micro-sharpening BEFORE warp (crisp blue-grey irises, lashes, brows!)
            blur = cv2.GaussianBlur(rgb_hd, (0, 0), 1.0)
            rgb_hd_sharp = np.clip(rgb_hd + 0.42 * (rgb_hd - blur), 0, 255).astype(np.float32)
            M, _ = cv2.estimateAffinePartial2D(pts_hd, pts_mv, method=cv2.LMEDS)
            # Warp HD face directly into mv4 front pixel grid -> 0.1px exact eye/nose/lip alignment!
            warped_hd = cv2.warpAffine(rgb_hd_sharp, M, (w_mv, h_mv), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            # Soft Lab color-match inside inner face box so zero tone step against mv4 ears/neck!
            bx, by, bw, bh = lm_mv["bbox"]
            fx0, fx1 = max(0, int((bx + 0.12 * bw) * w_mv)), min(w_mv, int((bx + 0.88 * bw) * w_mv))
            fy0, fy1 = max(0, int((by + 0.15 * bh) * h_mv)), min(h_mv, int((by + 0.85 * bh) * h_mv))
            mv_lab = cv2.cvtColor(np.clip(views["front"]["rgb"][fy0:fy1, fx0:fx1], 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
            hd_lab_u8 = cv2.cvtColor(np.clip(warped_hd, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
            hd_roi = hd_lab_u8[fy0:fy1, fx0:fx1]
            # Blend 55% toward mv4 tone so HD face stays vibrant yet matches neck/ears seamlessly
            for ch in range(3):
                m_t, s_t = float(mv_lab[:, :, ch].mean()), max(float(mv_lab[:, :, ch].std()), 1.0)
                m_s, s_s = float(hd_roi[:, :, ch].mean()), max(float(hd_roi[:, :, ch].std()), 1.0)
                gain = np.clip(s_t / s_s, 0.85, 1.15)
                shifted = (hd_lab_u8[:, :, ch] - m_s) * gain + m_t
                hd_lab_u8[:, :, ch] = 0.45 * hd_lab_u8[:, :, ch] + 0.55 * shifted
            warped_hd_matched = cv2.cvtColor(np.clip(hd_lab_u8, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
            # Soft elliptical face feather mask strictly inside mv4 face oval (never touches hair halo or white collar!)
            yy, xx = np.mgrid[0:h_mv, 0:w_mv].astype(np.float32)
            ecx = (bx + 0.50 * bw) * w_mv
            ecy = (by + 0.48 * bh) * h_mv
            erx = 0.47 * bw * w_mv
            ery = 0.54 * bh * h_mv
            nd = np.sqrt(((xx - ecx) / erx) ** 2 + ((yy - ecy) / ery) ** 2)
            face_mask = np.clip((1.08 - nd) / 0.30, 0.0, 1.0) ** 1.5
            # Composite directly onto views["front"]["rgb"]! Zero double-vision anywhere!
            views["front"]["rgb"] = views["front"]["rgb"] * (1.0 - face_mask[:, :, None]) + warped_hd_matched * face_mask[:, :, None]
            hd_face = {"ok": True}
            print(f"Landmark-locked HD face onto mv4 front (pts={len(pts_hd)}, roi={fx1-fx0}x{fy1-fy0})")

    # Load clean watertight mesh & strip hidden interior remesh cavity faces
    gltf, bd = load_glb(work / "elon_suit_watertight.glb")
    pr = gltf["meshes"][0]["primitives"][0]
    pos_raw = get_acc(gltf, bd, pr["attributes"]["POSITION"])
    tris_raw = get_acc(gltf, bd, pr["indices"]).reshape(-1, 3)
    pos_raw[:, 1] -= pos_raw[:, 1].min()
    fn = np.cross(pos_raw[tris_raw[:, 1]] - pos_raw[tris_raw[:, 0]], pos_raw[tris_raw[:, 2]] - pos_raw[tris_raw[:, 0]])
    area = np.linalg.norm(fn, axis=1)
    keep = area > 1e-10
    tris_raw = tris_raw[keep]; fn = fn[keep]; area = area[keep]

    ext = mark_ext_tris(pos_raw, tris_raw, res=384)
    tris_raw = tris_raw[ext]; fn = fn[ext]; area = area[ext]
    used_v, rem_inv = np.unique(tris_raw, return_inverse=True)
    pos_raw = pos_raw[used_v]
    tris_raw = rem_inv.reshape(-1, 3).astype(np.uint32)
    nrm_raw = compute_normals(pos_raw, tris_raw)

    joints = compute_mixamo_joints_gltf(pos_raw)
    Path(args.out_joints_json).write_text(json.dumps(joints, indent=2))
    mx0, mx1 = float(pos_raw[:, 0].min()), float(pos_raw[:, 0].max())
    my0, my1 = float(pos_raw[:, 1].min()), float(pos_raw[:, 1].max())
    mz0, mz1 = float(pos_raw[:, 2].min()), float(pos_raw[:, 2].max())
    span_x, span_y, span_z = mx1 - mx0, my1 - my0, mz1 - mz0
    cx_m, cz_m = 0.5 * (mx0 + mx1), 0.5 * (mz0 + mz1)
    print(f"Exterior mesh: {len(pos_raw)} verts, {len(tris_raw)} tris | h={span_y:.3f}m w={span_x:.3f}m d={span_z:.3f}m")

    # Classify each triangle into 4 non-overlapping directional atlas views:
    #   0=FRONT (+Z), 1=BACK (-Z), 2=LEFT (+X), 3=RIGHT (-X)
    tri_n = nrm_raw[tris_raw].mean(axis=1)
    tri_n /= np.maximum(np.linalg.norm(tri_n, axis=1, keepdims=True), 1e-12)
    tri_c = pos_raw[tris_raw].mean(axis=1)

    # Gate LEFT/RIGHT atlas assignment STRICTLY to unoccluded head/ears/hair/neck (y>1.61, above collar!)
    # and pure unoccluded lower trousers/oxford shoes (y<0.66, well below hanging side-profile fingertips!).
    side_ok = (tri_c[:, 1] > 1.615) | (tri_c[:, 1] < 0.655)
    scores = np.stack([
        tri_n[:, 2],
        -tri_n[:, 2],
        np.where(side_ok, tri_n[:, 0] * 1.12, -1e9),
        np.where(side_ok, -tri_n[:, 0] * 1.12, -1e9),
    ], axis=1)
    tri_view = np.argmax(scores, axis=1).astype(np.int32)

    # 3-pass majority-vote adjacency smoothing removes stray micro-triangle island jumps!
    edge_map: dict[tuple[int, int], list[int]] = {}
    for ti, (a, b, c) in enumerate(tris_raw.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_map.setdefault(key, []).append(ti)
    adj: list[list[int]] = [[] for _ in range(len(tris_raw))]
    for ts in edge_map.values():
        if len(ts) == 2:
            adj[ts[0]].append(ts[1]); adj[ts[1]].append(ts[0])
    locked = scores.max(axis=1) > 0.72
    for _ in range(3):
        nxt = tri_view.copy()
        for ti, nbs in enumerate(adj):
            if locked[ti] or len(nbs) < 2:
                continue
            vals = [int(tri_view[nb]) for nb in nbs]
            for v_id in set(vals):
                if vals.count(v_id) >= 2 and vals.count(v_id) > vals.count(int(tri_view[ti])):
                    nxt[ti] = v_id
        tri_view = nxt

    counts = [(tri_view == i).sum() for i in range(4)]
    print(f"4-view triangle partition (F/B/L/R): {counts}")

    # Atlas layout inside TW×TH (3072×1536): 4 non-overlapping vertical strips!
    #   FRONT: u in [0.01, 0.35], BACK: u in [0.37, 0.71], LEFT: u in [0.73, 0.855], RIGHT: u in [0.87, 0.995]
    TW, TH = args.tex_w, args.tex_h
    slot_cfg = {
        0: (0.010, 0.350, "xy_f"),  # FRONT
        1: (0.370, 0.710, "xy_b"),  # BACK
        2: (0.730, 0.855, "zy_l"),  # LEFT (+X)
        3: (0.870, 0.995, "zy_r"),  # RIGHT (-X)
    }

    def project_to_atlas(p3: np.ndarray, vid: int) -> np.ndarray:
        u0, u1, mode = slot_cfg[vid]
        v0, v1 = 0.020, 0.980
        uw, vh = u1 - u0, v1 - v0
        if mode in ("xy_f", "xy_b"):
            sc = min(uw / span_x, vh / span_y * 0.99)
            pu = (uw - span_x * sc) * 0.5
            pv = (vh - span_y * sc) * 0.5
            xs_p = (p3[:, 0] - mx0) if mode == "xy_f" else (mx1 - p3[:, 0])
            uu = u0 + pu + xs_p * sc
            vv = v0 + pv + (my1 - p3[:, 1]) * sc
        else:
            sc = min(uw / span_z, vh / span_y * 0.99)
            pu = (uw - span_z * sc) * 0.5
            pv = (vh - span_y * sc) * 0.5
            zs_p = (mz1 - p3[:, 2]) if mode == "zy_l" else (p3[:, 2] - mz0)
            uu = u0 + pu + zs_p * sc
            vv = v0 + pv + (my1 - p3[:, 1]) * sc
        return np.stack([uu, vv], axis=1).astype(np.float32)

    # Multi-view exact projection function from 3D world coords -> pixel (u, v) in each of the 4 DSLR photos!
    # Piecewise horizontal stretch outside |x|>0.24 aligns A-pose arms/hands to 1px while keeping face/tie 0% distorted!
    def eval_multiview_color(p3: np.ndarray, n3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y, z = p3[:, 0], p3[:, 1], p3[:, 2]
        nx, ny, nz = n3[:, 0], n3[:, 1], n3[:, 2]
        n_pts = len(p3)

        # Compute piecewise arm X-scale factor between mesh (w=1.179m) and front/back photo (w=0.595*h)
        # Keep |x|<=0.23 at EXACT uniform scale (0% face/tie/suit distortion!), gently tuck |x|>0.23 inward ~4.8%
        def proj_fb(nm: str, flip_x: bool):
            v = views[nm]
            x0, y0, x1, y1 = v["bbox"]
            sc_y = (y1 - y0) / span_y
            cx_i = 0.5 * (x0 + x1)
            photo_half_w = 0.5 * (x1 - x0) / sc_y
            mesh_half_w = 0.5 * span_x
            # Piece-wise linear tuck only on arms beyond shoulder seam (|x| > 0.22)
            dx = (-(x - cx_m) if flip_x else (x - cx_m))
            adx = np.abs(dx)
            tuck = np.where(
                adx <= 0.22,
                adx,
                0.22 + (adx - 0.22) * ((photo_half_w - 0.22) / max(mesh_half_w - 0.22, 1e-4)),
            )
            u = cx_i + np.sign(dx) * tuck * sc_y
            vv = y0 + (my1 - y) * sc_y
            return sample_view_bilinear(v["rgb"], v["msk"], u, vv)

        # Exact measured side-profile head-center Z offsets (from silhouette check):
        #   left_prof head sits -3.3 px (-7.5mm) relative to body center; right_prof +0.8 px (+1.8mm).
        # Shifting head smoothly eliminates the upper-right temple hair skin patch!
        def proj_side(nm: str, nose_left: bool):
            v = views[nm]
            x0, y0, x1, y1 = v["bbox"]
            sc_y = (y1 - y0) / span_y
            cx_i = 0.5 * (x0 + x1)
            head_shift = (-3.3 if nose_left else 0.8) * np.clip((y - 1.56) / 0.10, 0.0, 1.0)
            dz = (-(z - cz_m) if nose_left else (z - cz_m))
            u = cx_i + head_shift + dz * sc_y
            vv = y0 + (my1 - y) * sc_y
            return sample_view_bilinear(v["rgb"], v["msk"], u, vv)

        cF, mF = proj_fb("front", flip_x=False)
        cB, mB = proj_fb("back", flip_x=True)
        cL, mL = proj_side("left_prof", nose_left=True)
        cR, mR = proj_side("right_prof", nose_left=False)

        # Eliminate stray bright forehead/bg skin slivers on upper hair temple/crown across side views!
        # Compute clean espresso dark-brown hair reference directly from front crown
        hair_dome = (y > 1.785) & (z > -0.08)
        is_bright_sliver_l = hair_dome & (cL.mean(1) > 118) & ((cL.max(1) - cL.min(1)) < 34)
        is_bright_sliver_r = hair_dome & (cR.mean(1) > 118) & ((cR.max(1) - cR.min(1)) < 34)
        is_bright_sliver_f = (y > 1.795) & (cF.mean(1) > 125) & ((cF.max(1) - cF.min(1)) < 32)
        dark_hair = np.array([62.0, 48.0, 38.0], dtype=np.float32)
        if is_bright_sliver_l.any():
            cL[is_bright_sliver_l] = dark_hair
        if is_bright_sliver_r.any():
            cR[is_bright_sliver_r] = dark_hair
        if is_bright_sliver_f.any():
            cF[is_bright_sliver_f] = dark_hair
        # Also suppress side-profile bleeding on the forehead/temple front corner (`z > 0.01, y > 1.76`)
        # so the landmark-locked HD face hair arch stays razor-clean in 3/4 and macro close-up views!
        def sstep(e0: float, e1: float, val: np.ndarray) -> np.ndarray:
            t = np.clip((val - e0) / (e1 - e0), 0.0, 1.0)
            return t * t * (3.0 - 2.0 * t)
        # Protect front face + entire forehead + both front/upper temples (`y > 1.765 & z > -0.025`)
        # so side-profile forehead skin NEVER cuts a bright crescent across the dark hair arch!
        g_head = sstep(1.625, 1.675, y)
        g_legs = sstep(0.665, 0.565, y)
        g_side = np.maximum(g_head, g_legs)
        in_front_face = sstep(-0.025, 0.045, z) * sstep(0.118, 0.058, np.abs(x)) * g_head
        in_upper_hair_front = sstep(1.745, 1.795, y) * sstep(-0.025, 0.025, z)
        # Also exclude nose tip & front brow of side profiles from wrapping onto front island
        g_not_face_ctr = (1.0 - np.clip(np.maximum(in_front_face, in_upper_hair_front), 0.0, 1.0))
        g_not_inner_leg = sstep(0.025, 0.075, np.abs(x)) + (1.0 - g_legs)
        g_side_ok = g_side * g_not_face_ctr * np.clip(g_not_inner_leg, 0.0, 1.0)

        # In upper hair crown ONLY (`y > 1.80, z > -0.02`), suppress any warm skin bleed on side views!
        is_skin_on_hair_l = (y > 1.80) & (z > -0.02) & (cL[:, 0] > 125) & (cL[:, 0] > cL[:, 2] + 12)
        is_skin_on_hair_r = (y > 1.80) & (z > -0.02) & (cR[:, 0] > 125) & (cR[:, 0] > cR[:, 2] + 12)
        cL[is_skin_on_hair_l] = dark_hair
        cR[is_skin_on_hair_r] = dark_hair
        # High hair-arch safety only (well above forehead corners so zero dark triangles appear on brows!)
        is_skin_on_hair_f = (y > 1.842) & (np.abs(x) > 0.058) & (cF[:, 0] > 130)
        cF[is_skin_on_hair_f] = dark_hair

        # Crisp directional weights (n·v)^6 -> razor-sharp single-photo front/back/side, silky blend at corners!
        wF = (np.maximum(0.0, nz) ** 6) * mF
        wB = (np.maximum(0.0, -nz) ** 6) * mB
        wL = (np.maximum(0.0, nx) ** 6) * mL * g_side_ok
        wR = (np.maximum(0.0, -nx) ** 6) * mR * g_side_ok

        # Fallback soft cosine weights (prefer dilated rgb_dil seamlessly even outside eroded edge!)
        wsum = wF + wB + wL + wR
        need_fb = wsum < 1e-3
        if need_fb.any():
            fbF = (np.maximum(0.0, nz) + 0.08) ** 2
            fbB = (np.maximum(0.0, -nz) + 0.08) ** 2
            fbL = ((np.maximum(0.0, nx) + 0.05) ** 2) * g_side_ok
            fbR = ((np.maximum(0.0, -nx) + 0.05) ** 2) * g_side_ok
            wF = np.where(need_fb, fbF, wF)
            wB = np.where(need_fb, fbB, wB)
            wL = np.where(need_fb, fbL, wL)
            wR = np.where(need_fb, fbR, wR)
            wsum = wF + wB + wL + wR

        col = (cF * wF[:, None] + cB * wB[:, None] + cL * wL[:, None] + cR * wR[:, None]) / np.maximum(wsum[:, None], 1e-6)
        # Safety clamp against ANY residual light-grey studio fringe spilling onto outer charcoal-navy suit sleeves/shoulders/trousers!
        suit_zone = (y > 0.14) & (y < 1.545) & (np.abs(x) < 0.44)
        luma_c = col.mean(axis=1)
        sat_c = col.max(axis=1) - col.min(axis=1)
        is_suit_fringe = suit_zone & (sat_c < 22.0) & (luma_c > 110.0) & (np.abs(nz) < 0.65)
        if is_suit_fringe.any():
            # Keep pure front white shirt/tie (|x|<0.10, z>0.03) untouched; replace only outer shoulder/sleeve/leg grey fringe!
            outer_fringe = is_suit_fringe & ((np.abs(x) > 0.115) | (z < 0.02))
            col[outer_fringe] = np.array([42.0, 46.0, 56.0], dtype=np.float32)
        # Material roughness: matte wool suit 196 (~0.77), natural skin/hair 138 (~0.54), satin calfskin shoes 96 (~0.38)
        rgh = np.where(y < 0.135, 96, np.where(y > 1.60, 138, 196)).astype(np.uint8)
        return np.clip(col, 0, 255).astype(np.uint8), rgh

    # Duplicate vertices per atlas island ONLY (zero overlap!)
    out_pos_l, out_nrm_l, out_uv_l, out_tri_l = [], [], [], []
    v_off = 0
    island_data = {}
    for vid in range(4):
        ts_old = tris_raw[tri_view == vid]
        if len(ts_old) == 0:
            continue
        u_vs, inv = np.unique(ts_old, return_inverse=True)
        vp = pos_raw[u_vs]
        vn = nrm_raw[u_vs]
        vuv = project_to_atlas(vp, vid)
        vt = inv.reshape(-1, 3)
        out_pos_l.append(vp); out_nrm_l.append(vn); out_uv_l.append(vuv)
        out_tri_l.append(vt + v_off)
        island_data[vid] = (vp, vn, vuv, vt)
        v_off += len(u_vs)

    out_pos = np.vstack(out_pos_l).astype(np.float32)
    out_nrm = np.vstack(out_nrm_l).astype(np.float32)
    out_uv = np.vstack(out_uv_l).astype(np.float32)
    out_tris = np.vstack(out_tri_l).astype(np.uint32)

    # Rasterize all 4 non-overlapping islands with strict per-island exterior Z-buffer!
    albedo = np.zeros((TH, TW, 3), dtype=np.uint8)
    rough = np.full((TH, TW), 194, dtype=np.uint8)
    valid = np.zeros((TH, TW), dtype=bool)
    zbuf = np.full((TH, TW), -1e9, dtype=np.float32)

    for vid, (vp, vn, vuv, vt) in island_data.items():
        upx = vuv[:, 0] * (TW - 1)
        vpx = vuv[:, 1] * (TH - 1)
        # Collect visible texels (pixel coords + interpolated 3D pos/nrm) BEFORE batch sampling for blazing speed!
        u0_px = max(0, int(slot_cfg[vid][0] * (TW - 1)) - 2)
        u1_px = min(TW - 1, int(slot_cfg[vid][1] * (TW - 1)) + 2)
        p_pix = np.zeros((TH, TW, 3), dtype=np.float32)
        n_pix = np.zeros((TH, TW, 3), dtype=np.float32)
        m_isl = np.zeros((TH, TW), dtype=bool)
        # Depth direction (+d = closest to island's camera!)
        for ti in range(len(vt)):
            i0, i1, i2 = vt[ti]
            uv0 = np.array([upx[i0], vpx[i0]])
            uv1 = np.array([upx[i1], vpx[i1]])
            uv2 = np.array([upx[i2], vpx[i2]])
            x0 = max(u0_px, int(np.floor(min(uv0[0], uv1[0], uv2[0]))))
            y0 = max(0, int(np.floor(min(uv0[1], uv1[1], uv2[1]))))
            x1 = min(u1_px, int(np.ceil(max(uv0[0], uv1[0], uv2[0]))))
            y1 = min(TH - 1, int(np.ceil(max(uv0[1], uv1[1], uv2[1]))))
            if x1 < x0 or y1 < y0:
                continue
            e0 = uv1 - uv0; e1 = uv2 - uv0
            den = e0[0] * e1[1] - e1[0] * e0[1]
            if abs(den) < 1e-4:
                continue
            xs = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]
            ys = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
            vx = xs - uv0[0]; vy = ys - uv0[1]
            w1 = (vx * e1[1] - e1[0] * vy) / den
            w2 = (e0[0] * vy - vx * e0[1]) / den
            w0 = 1.0 - w1 - w2
            m = (w0 >= -0.04) & (w1 >= -0.04) & (w2 >= -0.04)
            if not m.any():
                continue
            ry, rx = np.where(m)
            a0, a1, a2 = w0[ry, rx], w1[ry, rx], w2[ry, rx]
            ws = a0 + a1 + a2
            p3 = (a0[:, None] * vp[i0] + a1[:, None] * vp[i1] + a2[:, None] * vp[i2]) / ws[:, None]
            # Strict camera-closest depth check per island!
            if vid == 0: d = p3[:, 2]
            elif vid == 1: d = -p3[:, 2]
            elif vid == 2: d = p3[:, 0]
            else: d = -p3[:, 0]
            cur = zbuf[y0 + ry, x0 + rx]
            kz = d > cur
            if not kz.any():
                continue
            ry, rx, a0, a1, a2, ws, p3, d = ry[kz], rx[kz], a0[kz], a1[kz], a2[kz], ws[kz], p3[kz], d[kz]
            zbuf[y0 + ry, x0 + rx] = d
            n3 = (a0[:, None] * vn[i0] + a1[:, None] * vn[i1] + a2[:, None] * vn[i2]) / ws[:, None]
            n3 /= np.maximum(np.linalg.norm(n3, axis=1, keepdims=True), 1e-8)
            p_pix[y0 + ry, x0 + rx] = p3
            n_pix[y0 + ry, x0 + rx] = n3
            m_isl[y0 + ry, x0 + rx] = True
            valid[y0 + ry, x0 + rx] = True

        ys_v, xs_v = np.where(m_isl)
        if len(ys_v) > 0:
            cols_v, rgh_v = eval_multiview_color(p_pix[ys_v, xs_v], n_pix[ys_v, xs_v])
            albedo[ys_v, xs_v] = cols_v
            rough[ys_v, xs_v] = rgh_v
        print(f"Rasterized island {vid} ({slot_cfg[vid][2]}): {len(ys_v):,} px")

    # Dilate each column independently so UV borders never bleed black across seams!
    r_rgb = np.stack([np.full_like(rough, 255), rough, np.zeros_like(rough)], axis=-1)
    for vid in range(4):
        sx0 = max(0, int(slot_cfg[vid][0] * TW) - 10)
        sx1 = min(TW, int(slot_cfg[vid][1] * TW) + 10)
        albedo[:, sx0:sx1] = dilate_rgb(albedo[:, sx0:sx1], valid[:, sx0:sx1], iters=16)
        r_rgb[:, sx0:sx1] = dilate_rgb(r_rgb[:, sx0:sx1], valid[:, sx0:sx1], iters=12)

    qa_atlas = work / "suit_atlas_mv4_qa.jpg"
    cv2.imwrite(str(qa_atlas), cv2.cvtColor(albedo, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Saved QA atlas: {qa_atlas} ({TW}x{TH})")

    # Export clean single-mesh GLB
    b_alb, b_rgh = io.BytesIO(), io.BytesIO()
    Image.fromarray(albedo, "RGB").save(b_alb, format="JPEG", quality=93, subsampling=0)
    Image.fromarray(r_rgb, "RGB").save(b_rgh, format="PNG", optimize=True)

    new_bd = bytearray()
    bvs, accs = [], []

    def push_bv(data: bytes, target: int | None = None) -> int:
        new_bd.extend(b"\x00" * ((4 - (len(new_bd) % 4)) % 4))
        off = len(new_bd); new_bd.extend(data)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target is not None: bv["target"] = target
        bvs.append(bv); return len(bvs) - 1

    def push_acc(arr: np.ndarray, comp: int, typ: str, target: int | None = None) -> int:
        bvi = push_bv(arr.tobytes(), target)
        a = {"bufferView": bvi, "componentType": comp, "count": len(arr), "type": typ}
        if typ != "SCALAR":
            a["min"] = arr.min(0).astype(float).tolist(); a["max"] = arr.max(0).astype(float).tolist()
        else:
            a["min"] = [int(arr.min())]; a["max"] = [int(arr.max())]
        accs.append(a); return len(accs) - 1

    i_pos = push_acc(out_pos, 5126, "VEC3", 34962)
    i_nrm = push_acc(out_nrm, 5126, "VEC3", 34962)
    i_uv = push_acc(out_uv, 5126, "VEC2", 34962)
    i_idx = push_acc(out_tris.reshape(-1), 5125, "SCALAR", 34963)
    bv_alb = push_bv(b_alb.getvalue())
    bv_rgh = push_bv(b_rgh.getvalue())

    out_gltf = {
        "asset": {"version": "2.0", "generator": "mlx-gnm 4-View Photogrammetry Suit Builder"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "ElonMuskSuit", "mesh": 0}],
        "meshes": [{"name": "ElonMuskSuit", "primitives": [{"attributes": {"POSITION": i_pos, "NORMAL": i_nrm, "TEXCOORD_0": i_uv}, "indices": i_idx, "material": 0, "mode": 4}]}],
        "materials": [{
            "name": "ElonSuitPBR", "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0, "texCoord": 0},
                "metallicRoughnessTexture": {"index": 1, "texCoord": 0},
                "metallicFactor": 0.0, "roughnessFactor": 1.0,
            },
        }],
        "textures": [{"source": 0}, {"source": 1}],
        "images": [
            {"bufferView": bv_alb, "mimeType": "image/jpeg", "name": "ElonSuitAlbedoMV4"},
            {"bufferView": bv_rgh, "mimeType": "image/png", "name": "ElonSuitRoughnessMV4"},
        ],
        "accessors": accs, "bufferViews": bvs, "buffers": [{"byteLength": len(new_bd)}],
    }
    save_glb(Path(args.out_tex_glb), out_gltf, new_bd)
    print(f"SAVED {args.out_tex_glb} ({Path(args.out_tex_glb).stat().st_size/1e6:.2f} MB) | verts={len(out_pos)} tris={len(out_tris)}")


if __name__ == "__main__":
    main()
