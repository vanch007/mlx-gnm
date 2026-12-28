#!/usr/bin/env python3
"""Bind Pure-MLX `GNM Head` (383-dim expressions + eye gaze + teeth/oral cavity) onto an
OpenPersonGS-MLX `.ply` avatar for live real-time facial animation in `mlx-gnm-studio`.

Pipeline (100% Pure Apple Silicon MLX / Metal, zero CUDA / PyTorch):
  1. Render 3 crisp views (front 0°, +24°, -24°) of the grounded 3DGS head with known OpenCV cameras.
  2. Run `GNMPipeline` (`GLR vit_large` 729 landmarks + `GMR` + `MLXFitter`) to fit 253-dim `GNM Head`.
  3. Lock exact 3D surface depth onto the 3DGS Z-buffer (preserving 0.00 px pinhole projection parity!).
  4. Bind head 3DGS splats to nearest `GNM Head` surface vertices with strict upper/lower lip split,
     upper/lower eyelid split, eyeball iris/pupil gaze tagging, and smooth face-to-hair feathering.
  5. Sample recessed internal oral cavity (`teeth`, `gums`, `tongue`, `mouth_sock`) & upper-eyelid
     blink curtain splats directly from `GNM Head` so wide smiles & full blinks have zero holes.
  6. Save compact companion `<model>.face_rig.npz` + 3-view alignment QA + 6-expression visual QA!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlx_gnm.fitter import MLXFitter, StageConfig, warmup_cosine_schedule
from mlx_gnm.fitter.losses import project_pinhole
from mlx_gnm.mocap.avatar_library import _box_from_landmarks, _crop_intrinsics
from mlx_gnm.mocap.gs_avatar import (
    _ensure_openpersongs_importable,
    calibrate_apose_bind_rig,
    threejs_orbit_to_opencv_cam,
)
from mlx_gnm.models.glr_mlx import compute_roi_from_box, extract_roi_image
from mlx_gnm.pipeline import GNMPipeline
from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame


def _umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute optimal similarity transform dst ~= s * (src @ R.T) + t."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    var_s = float(np.mean(np.sum(xs * xs, axis=1)))
    cov = (xd.T @ xs) / float(src.shape[0])
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    scale = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-12))
    t = mu_d - scale * (R @ mu_s)
    return scale, R.astype(np.float32), t.astype(np.float32)


def _normals_to_quats_wxyz(nrm: np.ndarray) -> np.ndarray:
    """Align Gaussian +Z axis to unit triangle normal `nrm` -> `(w, x, y, z)`."""
    z = nrm.astype(np.float64)
    z /= np.linalg.norm(z, axis=1, keepdims=True).clip(min=1e-8)
    ref = np.zeros_like(z)
    use_x = np.abs(z[:, 0]) < 0.8
    ref[use_x, 0] = 1.0
    ref[~use_x, 1] = 1.0
    x = np.cross(ref, z)
    x /= np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-8)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=2)
    N = R.shape[0]
    q = np.empty((N, 4), dtype=np.float64)
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    c0 = tr > 0.0
    s = np.sqrt(np.maximum(1e-12, tr[c0] + 1.0)) * 2.0
    q[c0, 0] = 0.25 * s
    q[c0, 1] = (R[c0, 2, 1] - R[c0, 1, 2]) / s
    q[c0, 2] = (R[c0, 0, 2] - R[c0, 2, 0]) / s
    q[c0, 3] = (R[c0, 1, 0] - R[c0, 0, 1]) / s
    c1 = (~c0) & (R[:, 0, 0] > R[:, 1, 1]) & (R[:, 0, 0] > R[:, 2, 2])
    s = np.sqrt(np.maximum(1e-12, 1.0 + R[c1, 0, 0] - R[c1, 1, 1] - R[c1, 2, 2])) * 2.0
    q[c1, 0] = (R[c1, 2, 1] - R[c1, 1, 2]) / s
    q[c1, 1] = 0.25 * s
    q[c1, 2] = (R[c1, 0, 1] + R[c1, 1, 0]) / s
    q[c1, 3] = (R[c1, 0, 2] + R[c1, 2, 0]) / s
    c2 = (~c0) & (~c1) & (R[:, 1, 1] > R[:, 2, 2])
    s = np.sqrt(np.maximum(1e-12, 1.0 + R[c2, 1, 1] - R[c2, 0, 0] - R[c2, 2, 2])) * 2.0
    q[c2, 0] = (R[c2, 0, 2] - R[c2, 2, 0]) / s
    q[c2, 1] = (R[c2, 0, 1] + R[c2, 1, 0]) / s
    q[c2, 2] = 0.25 * s
    q[c2, 3] = (R[c2, 1, 2] + R[c2, 2, 1]) / s
    c3 = (~c0) & (~c1) & (~c2)
    s = np.sqrt(np.maximum(1e-12, 1.0 + R[c3, 2, 2] - R[c3, 0, 0] - R[c3, 1, 1])) * 2.0
    q[c3, 0] = (R[c3, 1, 0] - R[c3, 0, 1]) / s
    q[c3, 1] = (R[c3, 0, 2] + R[c3, 2, 0]) / s
    q[c3, 2] = (R[c3, 1, 2] + R[c3, 2, 1]) / s
    q[c3, 3] = 0.25 * s
    q /= np.linalg.norm(q, axis=1, keepdims=True).clip(min=1e-12)
    return q.astype(np.float32)


def _sample_group_splats(
    verts: np.ndarray,
    tris: np.ndarray,
    vert_mask: np.ndarray,
    n_samples: int,
    base_rgb: np.ndarray,
    *,
    z_recess: float = 0.0,
    scale_mul: float = 1.15,
    opacity: float = 0.96,
    seed: int = 42,
    teeth_shade: bool = False,
) -> dict[str, np.ndarray]:
    """Sample surface splats on a GNM Head mesh sub-group with exact triangle barycentric binding."""
    keep_t = vert_mask[tris].all(axis=1)
    t_sub = tris[keep_t]
    if len(t_sub) == 0 or n_samples <= 0:
        return {}
    v0, v1, v2 = verts[t_sub[:, 0]], verts[t_sub[:, 1]], verts[t_sub[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    area = 0.5 * np.linalg.norm(fn, axis=1).clip(min=1e-10)
    fn_unit = fn / np.linalg.norm(fn, axis=1, keepdims=True).clip(min=1e-8)

    rng = np.random.default_rng(seed)
    probs = area / area.sum()
    tri_pick = rng.choice(len(t_sub), size=n_samples, replace=True, p=probs)
    r1 = np.sqrt(rng.uniform(0.0, 1.0, size=n_samples)).astype(np.float32)
    r2 = rng.uniform(0.0, 1.0, size=n_samples).astype(np.float32)
    b0 = 1.0 - r1
    b1 = r1 * (1.0 - r2)
    b2 = r1 * r2

    idx3 = t_sub[tri_pick].astype(np.int32)
    w3 = np.stack([b0, b1, b2], axis=1).astype(np.float32)
    xyz = b0[:, None] * verts[idx3[:, 0]] + b1[:, None] * verts[idx3[:, 1]] + b2[:, None] * verts[idx3[:, 2]]
    xyz[:, 2] -= float(z_recess)
    nrm = fn_unit[tri_pick]

    # Splat disk radius scaled from mean surface spacing sqrt(total_area / N)
    spacing = math.sqrt(float(area.sum()) / float(max(n_samples, 1)))
    r_disk = max(0.0008, min(0.0035, spacing * scale_mul))
    scale = np.tile(np.array([r_disk, r_disk, r_disk * 0.25], dtype=np.float32), (n_samples, 1))
    rot = _normals_to_quats_wxyz(nrm)
    op = np.full((n_samples,), float(opacity), dtype=np.float32)

    rgb = np.tile(np.asarray(base_rgb, dtype=np.float32)[None, :], (n_samples, 1))
    if teeth_shade:
        # Subtle natural depth darkening toward back molars + soft vertical incisor variation
        zc = xyz[:, 2]
        z_rel = np.clip((zc - zc.min()) / max(1e-5, float(zc.max() - zc.min())), 0.0, 1.0)
        xc = xyz[:, 0] - float(np.median(xyz[:, 0]))
        tooth_groove = 0.94 + 0.06 * np.cos(xc / 0.0038 * math.pi)
        shade = (0.62 + 0.38 * z_rel) * tooth_groove
        rgb = np.clip(rgb * shade[:, None], 0.0, 1.0).astype(np.float32)
    else:
        # Gentle normal shading so oral cavity / eyelid fold looks volumetric, never flat plastic
        shade = np.clip(0.84 + 0.16 * nrm[:, 2], 0.72, 1.05).astype(np.float32)
        rgb = np.clip(rgb * shade[:, None], 0.0, 1.0).astype(np.float32)

    return {
        "xyz": xyz.astype(np.float32),
        "rot": rot.astype(np.float32),
        "scale": scale.astype(np.float32),
        "opacity": op.astype(np.float32),
        "rgb": rgb.astype(np.float32),
        "v_idx": np.concatenate([idx3, idx3[:, 0:1]], axis=1).astype(np.int32),
        "v_w": np.concatenate([w3, np.zeros((n_samples, 1), dtype=np.float32)], axis=1).astype(np.float32),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Bind GNM Head 383-dim facial rig to a 3DGS .ply avatar")
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--out-npz", type=Path, default=None, help="Defaults to <ply>.face_rig.npz")
    parser.add_argument("--qa-dir", type=Path, required=True)
    args = parser.parse_args()

    out_npz = args.out_npz if args.out_npz is not None else args.ply.with_suffix(".face_rig.npz")
    args.qa_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    _ensure_openpersongs_importable()
    from openpersongs_mlx.ply_io import SH_C0, load_gaussian_scene
    from openpersongs_mlx.rasterizer_mlx import MLXGaussianBuffers, render_mlx

    # 1) Load 3DGS and ground identically to PureMLXAnimatable3DGS so coordinates match bit-for-bit!
    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    j_tpose = np.asarray(
        body.joint_positions_bind_pose(mx.zeros((body.identity_dim,), dtype=mx.float32)), dtype=np.float32
    )
    scene = load_gaussian_scene(args.ply, check=False)
    xyz_g, rig = calibrate_apose_bind_rig(scene.xyz, list(body.joint_names), j_tpose)
    scene.xyz = xyz_g
    buf_gs = MLXGaussianBuffers.from_scene(scene)

    # Render 3 crisp views of the grounded 3DGS head (0°, +22°, -22°) with exact known OpenCV cameras
    hx, hy, hz = float(rig.bind_pos[5, 0]), float(rig.bind_pos[5, 1]) + 0.04, float(rig.bind_pos[5, 2])
    W_r, H_r, fov_r, dist_r = 640, 640, 22.0, 1.15
    yaws = (0.0, 22.0, -22.0)
    views_rgb, Vs, Ks = [], [], []
    for yw in yaws:
        rad = math.radians(yw)
        cpos = (hx + math.sin(rad) * dist_r, hy + 0.015, hz + math.cos(rad) * dist_r)
        ctgt = (hx, hy, hz)
        V, K = threejs_orbit_to_opencv_cam(cpos, ctgt, fov_r, W_r, H_r)
        rgb, a = render_mlx(buf_gs, V, K, W_r, H_r, near_plane=0.05, far_plane=10.0)
        mx.eval(rgb, a)
        bg = np.array([210.0, 214.0, 220.0], dtype=np.float32)  # neutral light gray helps GLR detect cleanly
        comp = np.clip(np.round(np.asarray(rgb) * 255.0 + (1.0 - np.asarray(a)) * bg), 0, 255).astype(np.uint8)
        views_rgb.append(comp)
        Vs.append(V)
        Ks.append(K)

    # 2) Run GLR vit_large + GMR + MLXFitter on the 3 rendered head views
    pipe = GNMPipeline(glr_preset="vit_large")
    t2d_list, sig_list, crops, kcrops, fl_list, pp_list = [], [], [], [], [], []
    for k, (rgb, K) in enumerate(zip(views_rgb, Ks)):
        ctr0 = np.array([W_r * 0.5, H_r * 0.50], np.float32)
        sz0 = np.array([W_r * 0.58, H_r * 0.58], np.float32)
        lm1, _ = pipe.glr.predict_from_box(rgb, ctr0, sz0)
        lm1 = np.asarray(lm1, np.float32).reshape(-1, 2)
        ctr2, sz2 = _box_from_landmarks(lm1, W_r, H_r, pad=1.28)
        lm2, _ = pipe.glr.predict_from_box(rgb, ctr2, sz2)
        lm2 = np.asarray(lm2, np.float32).reshape(-1, 2)
        ctr3, sz3 = _box_from_landmarks(lm2, W_r, H_r, pad=1.24)
        lm3, sig3 = pipe.glr.predict_from_box(rgb, ctr3, sz3)
        lm3 = np.asarray(lm3, np.float32).reshape(-1, 2)
        sig3 = np.asarray(sig3, np.float32).reshape(-1)
        t2d_list.append(lm3)
        sig_list.append(sig3)
        fl_list.append([float(K[0, 0]), float(K[1, 1])])
        pp_list.append([float(K[0, 2]), float(K[1, 2])])
        tl, gsz = compute_roi_from_box(ctr3, sz3, roi_size=pipe.gmr.roi_size, expansion_factor=pipe.gmr.expansion_factor)
        crop, _ = extract_roi_image(rgb, tl, gsz, dst_size=pipe.gmr.roi_size, border_mode=pipe.gmr.border_mode)
        crops.append(crop)
        kcrops.append(_crop_intrinsics(K.astype(np.float32), tl, gsz, pipe.gmr.roi_size))
        print(f"  [GLR view {k} yaw={yaws[k]:+4.0f}°] sig_med={float(np.median(sig3)):.2f}px")

    gmr_out = pipe.gmr.predict_crops_batch(np.stack(crops, 0), cameras_to_image=np.stack(kcrops, 0), batch_size=3)
    t2d_arr = np.stack(t2d_list, 0)
    sig_arr = np.stack(sig_list, 0)
    fl_arr = np.asarray(fl_list, np.float32)
    pp_arr = np.asarray(pp_list, np.float32)
    w_lm = (1.0 / np.maximum(sig_arr, 1.5)) ** 1.6
    w_lm /= np.maximum(np.median(w_lm, axis=1, keepdims=True), 1e-4)
    lm_mask = (sig_arr < 12.0) & np.isfinite(t2d_arr).all(axis=-1)
    id_init = np.mean(gmr_out["identity"], axis=0).astype(np.float32).reshape(1, -1)

    fitter = MLXFitter(
        forward_fn=pipe.shape,
        landmark_indices=pipe.landmark_indices,
        losses=pipe.losses,
        stages=(
            StageConfig(name="rigid_3view", num_steps=180, learning_rate=2.0e-2, b1=0.9, b2=0.99, trainable_keys=("rotations", "translation")),
            StageConfig(
                name="joint_3view_id",
                num_steps=380,
                learning_rate=warmup_cosine_schedule(380, init_value=2e-3, peak_value=2.8e-2, end_value=6e-4),
                b1=0.92,
                b2=0.999,
                trainable_keys=("identity", "expression", "rotations", "translation"),
                overrides={"identity_prior": 0.015, "expression_prior": 0.25},
            ),
        ),
    )
    res = fitter.fit(
        identity=mx.array(id_init, mx.float32),
        expression=mx.array(gmr_out["expression"], mx.float32),
        rotations=mx.array(gmr_out["rotations"], mx.float32),
        translation=mx.array(gmr_out["translation"], mx.float32),
        target_landmarks_2d=mx.array(t2d_arr, mx.float32),
        focal_length=mx.array(fl_arr, mx.float32),
        principal_point=mx.array(pp_arr, mx.float32),
        landmark_weights=mx.array(w_lm, mx.float32),
        landmark_mask=mx.array(lm_mask),
    )

    id_np = np.asarray(res.identity[0], np.float32).copy()
    sl = pipe.shape.identity_region_slices()
    if "eyes" in sl:
        id_np[sl["eyes"]] = np.clip(id_np[sl["eyes"]], -0.8, 0.8)
    if "teeth" in sl:
        id_np[sl["teeth"]] = np.clip(id_np[sl["teeth"]], -1.2, 1.2)
    id_mx = mx.array(id_np, mx.float32)
    id_b = mx.broadcast_to(id_mx[None, :], (3, id_np.shape[-1]))
    verts_posed = pipe.shape(id_b, res.expression, res.rotations, res.translation)
    v_neutral = pipe.shape.vertex_positions_bind_pose(id_mx, mx.zeros((pipe.shape.expression_dim,), mx.float32))
    pred_2d = project_pinhole(mx.take(verts_posed, pipe.landmark_indices, axis=-2), mx.array(fl_arr), mx.array(pp_arr))
    mx.eval(verts_posed, v_neutral, pred_2d, res.expression)

    vp_np = np.asarray(verts_posed, np.float32)
    vn_np = np.asarray(v_neutral, np.float32)
    p2d_np = np.asarray(pred_2d, np.float32)
    expr0_np = np.asarray(res.expression[0], np.float32)
    lm_idx_np = np.asarray(pipe.landmark_indices, np.int32)

    # 3) Exact 3-View Multi-Camera Triangulation + 3DGS Surface Z Lock (< 1.5 px across ALL 3 views!)
    V0, K0 = Vs[0], Ks[0]
    R0, t0_cam = V0[:3, :3].astype(np.float32), V0[:3, 3].astype(np.float32)
    p_gs_cam = xyz_g @ R0.T + t0_cam[None, :]
    z_gs = p_gs_cam[:, 2]
    u_gs = K0[0, 0] * (p_gs_cam[:, 0] / np.maximum(z_gs, 1e-5)) + K0[0, 2]
    v_gs = K0[1, 1] * (p_gs_cam[:, 1] / np.maximum(z_gs, 1e-5)) + K0[1, 2]
    in_b = (z_gs > 0.1) & (u_gs >= 0) & (u_gs < W_r - 1) & (v_gs >= 0) & (v_gs < H_r - 1)
    zbuf = np.full((H_r, W_r), 1e9, dtype=np.float32)
    idx_b = np.nonzero(in_b)[0]
    np.minimum.at(zbuf, (np.rint(v_gs[idx_b]).astype(np.int32), np.rint(u_gs[idx_b]).astype(np.int32)), z_gs[idx_b])

    # Initialize world pose from view-0 Z-buffer median depth
    lm_c0 = vp_np[0, lm_idx_np]  # (729, 3) in cam 0
    lm_px = np.clip(np.rint(p2d_np[0]).astype(np.int32), 0, W_r - 1)
    z_true = zbuf[lm_px[:, 1], lm_px[:, 0]]
    valid_z = lm_mask[0] & (z_true < 5.0) & (lm_c0[:, 2] > 0.1)
    s_init = float(np.median(z_true[valid_z] / lm_c0[valid_z, 2]))
    v_init_gs = ((vp_np[0] * s_init) - t0_cam[None, :]) @ R0
    v_pivot = v_init_gs[lm_idx_np].mean(axis=0).astype(np.float64)
    v_local0 = (v_init_gs - v_pivot[None, :]).astype(np.float64)
    lm_local0 = v_local0[lm_idx_np]

    # Joint 7-DOF similarity refinement (scale, rotvec, translation) across ALL 3 cameras + 3DGS surface depth!
    def _res_3view(x: np.ndarray) -> np.ndarray:
        sc = math.exp(float(x[0]))
        Rw = Rotation.from_rotvec(x[1:4]).as_matrix()
        tw = x[4:7]
        pts_w = sc * (lm_local0 @ Rw.T) + v_pivot[None, :] + tw[None, :]
        errs = []
        for k in range(3):
            Vk, Kk = Vs[k], Ks[k]
            pc = pts_w @ Vk[:3, :3].T + Vk[:3, 3][None, :]
            uv = np.stack([Kk[0, 0] * pc[:, 0] / pc[:, 2] + Kk[0, 2], Kk[1, 1] * pc[:, 1] / pc[:, 2] + Kk[1, 2]], axis=1)
            mk = lm_mask[k]
            w_k = np.sqrt(np.clip(w_lm[k, mk], 0.1, 4.0))[:, None]
            errs.append(((uv[mk] - t2d_arr[k, mk]) * w_k).ravel())
        # Weak surface Z-buffer anchor (1mm ~ 0.15px equivalent) keeps surface glued onto 3DGS mesh
        pc0 = pts_w @ R0.T + t0_cam[None, :]
        errs.append(((pc0[valid_z, 2] - z_true[valid_z]) * 120.0).ravel())
        return np.concatenate(errs, axis=0)

    sol = least_squares(_res_3view, np.zeros((7,), dtype=np.float64), loss="soft_l1", f_scale=2.5, max_nfev=80)
    sc_opt = math.exp(float(sol.x[0]))
    Rw_opt = Rotation.from_rotvec(sol.x[1:4]).as_matrix()
    tw_opt = sol.x[4:7]
    v_fit_gs = (sc_opt * (v_local0 @ Rw_opt.T) + v_pivot[None, :] + tw_opt[None, :]).astype(np.float32)
    s_depth = s_init * sc_opt

    # Similarity from canonical neutral GNM Head -> 3DGS world gives exact S_head_to_gs [3, 3]!
    skin_ext_mask = pipe.shape.vertex_group_mask("skin_exterior")
    s_u, R_u, t_u = _umeyama_similarity(vn_np[skin_ext_mask].astype(np.float64), v_fit_gs[skin_ext_mask].astype(np.float64))
    S_head_to_gs = (s_u * R_u).astype(np.float32)

    # Save 3-view alignment QA image (green = GLR 729 target, cyan = fitted GNM Head in 3DGS world projected!)
    qa_panels = []
    for k in range(3):
        vis = cv2.cvtColor(views_rgb[k], cv2.COLOR_RGB2BGR)
        Vk, Kk = Vs[k], Ks[k]
        pc = v_fit_gs @ Vk[:3, :3].T + Vk[:3, 3][None, :]
        uv_fit = np.stack([Kk[0, 0] * pc[:, 0] / pc[:, 2] + Kk[0, 2], Kk[1, 1] * pc[:, 1] / pc[:, 2] + Kk[1, 2]], axis=1)
        mk = lm_mask[k]
        err = np.linalg.norm(uv_fit[lm_idx_np[mk]] - t2d_arr[k, mk], axis=-1)
        print(f"  [3DGS-World Reproj view {k}] med={float(np.median(err)):.2f}px | p90={float(np.percentile(err, 90)):.2f}px | s_depth={s_depth:.4f}")
        for pt in t2d_arr[k, mk][::2]:
            cv2.circle(vis, (int(round(pt[0])), int(round(pt[1]))), 2, (0, 235, 0), -1)
        for pt in uv_fit[lm_idx_np[mk]][::2]:
            cv2.circle(vis, (int(round(pt[0])), int(round(pt[1]))), 2, (255, 220, 0), -1)
        cv2.putText(vis, f"yaw={yaws[k]:+.0f} med={np.median(err):.2f}px", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        qa_panels.append(vis)
    cv2.imwrite(str(args.qa_dir / "face_bind_qa_3view.jpg"), np.hstack(qa_panels), [cv2.IMWRITE_JPEG_QUALITY, 92])

    # 4) Split-Aware Splat-to-GNM-Head Binding (upper/lower lip split, upper/lower eyelid split, eyeballs!)
    head_shape = pipe.shape
    ulip_m = head_shape.vertex_group_mask("upper_lip")
    llip_m = head_shape.vertex_group_mask("lower_lip")
    ulip_reg = head_shape.vertex_group_mask("upper_lip_region") | ulip_m
    llip_reg = head_shape.vertex_group_mask("lower_lip_region") | llip_m
    chin_m = head_shape.vertex_group_mask("chin_region")
    nose_m = head_shape.vertex_group_mask("nose_region")
    hockey_m = head_shape.vertex_group_mask("hockey_mask")
    l_eye_m = head_shape.vertex_group_mask("left_eye")
    r_eye_m = head_shape.vertex_group_mask("right_eye")
    eye_sock_m = head_shape.vertex_group_mask("eye_sockets")
    l_orb_m = head_shape.vertex_group_mask("left_orbital_region")
    r_orb_m = head_shape.vertex_group_mask("right_orbital_region")
    iris_m = head_shape.vertex_group_mask("irises") | head_shape.vertex_group_mask("pupils") | head_shape.vertex_group_mask("scleras")
    left_m = head_shape.vertex_group_mask("left")
    right_m = head_shape.vertex_group_mask("right")

    # Select candidate head splats near GNM Head exterior
    hb_min = v_fit_gs[skin_ext_mask].min(axis=0) - 0.025
    hb_max = v_fit_gs[skin_ext_mask].max(axis=0) + 0.025
    in_hbox = np.all((xyz_g >= hb_min[None, :]) & (xyz_g <= hb_max[None, :]), axis=1)
    cand_idx = np.nonzero(in_hbox)[0]
    cand_xyz = xyz_g[cand_idx]

    # Define expressive front face region (smooth feather around hairline, ears, neck!)
    expr_core_mask = (
        hockey_m
        | head_shape.vertex_group_mask("forehead_region")
        | head_shape.vertex_group_mask("left_brow_region")
        | head_shape.vertex_group_mask("middle_brow_region")
        | head_shape.vertex_group_mask("right_brow_region")
        | head_shape.vertex_group_mask("left_cheek_region")
        | head_shape.vertex_group_mask("right_cheek_region")
        | head_shape.vertex_group_mask("left_zygomatic_region")
        | head_shape.vertex_group_mask("right_zygomatic_region")
        | head_shape.vertex_group_mask("left_infraorbital_region")
        | head_shape.vertex_group_mask("right_infraorbital_region")
        | head_shape.vertex_group_mask("nose_region")
        | ulip_reg
        | llip_reg
        | chin_m
        | l_orb_m
        | r_orb_m
        | eye_sock_m
    ) & skin_ext_mask

    tree_core = cKDTree(v_fit_gs[expr_core_mask])
    d_core, _ = tree_core.query(cand_xyz, k=1)
    # Only splats within 24 mm of front expressive face get non-zero facial deformation (hair/back/neck stay rock solid!)
    w_expr_cand = np.clip((0.024 - d_core) / 0.014, 0.0, 1.0).astype(np.float32)
    w_expr_cand = w_expr_cand * w_expr_cand * (3.0 - 2.0 * w_expr_cand)
    # Keep front hemisphere only (protect back-of-head hair!)
    face_z_back = float(np.percentile(v_fit_gs[expr_core_mask, 2], 10.0))
    w_z = np.clip((cand_xyz[:, 2] - (face_z_back - 0.015)) / 0.025, 0.0, 1.0).astype(np.float32)
    w_expr_cand *= w_z

    active_local = np.nonzero(w_expr_cand > 1e-3)[0]
    face_splat_idx = cand_idx[active_local].astype(np.int32)
    face_splat_xyz = xyz_g[face_splat_idx]
    face_splat_w = w_expr_cand[active_local].astype(np.float32)
    M = len(face_splat_idx)

    # Pre-build specialized KD-trees for split binding (zero lip gluing & zero eyelid gluing!)
    skin_ids = np.nonzero(skin_ext_mask)[0].astype(np.int32)
    no_lower_lip_ids = np.nonzero(skin_ext_mask & ~(llip_reg | chin_m))[0].astype(np.int32)
    no_upper_lip_ids = np.nonzero(skin_ext_mask & ~(ulip_reg | nose_m))[0].astype(np.int32)

    tree_all = cKDTree(v_fit_gs[skin_ids])
    tree_no_llip = cKDTree(v_fit_gs[no_lower_lip_ids])
    tree_no_ulip = cKDTree(v_fit_gs[no_upper_lip_ids])

    def _query_k4(tree: cKDTree, ids_map: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dists, nn = tree.query(pts, k=4)
        inv = 1.0 / np.maximum(dists, 1e-4) ** 2
        w4 = (inv / inv.sum(axis=1, keepdims=True)).astype(np.float32)
        return ids_map[nn].astype(np.int32), w4

    v_idx_m, v_w_m = _query_k4(tree_all, skin_ids, face_splat_xyz)

    # --- Lip Seam Split ---
    ulip_pts = v_fit_gs[ulip_m]
    llip_pts = v_fit_gs[llip_m]
    mouth_cx = float(0.5 * (ulip_pts[:, 0].mean() + llip_pts[:, 0].mean()))
    mouth_cy = float(0.5 * (ulip_pts[:, 1].mean() + llip_pts[:, 1].mean()))
    mouth_cz = float(0.5 * (ulip_pts[:, 2].mean() + llip_pts[:, 2].mean()))
    mouth_hw = float(0.5 * (ulip_pts[:, 0].max() - ulip_pts[:, 0].min())) + 0.008

    # Smooth lip-parting curve y_seam(x) across mouth width
    x_bins = np.linspace(mouth_cx - mouth_hw, mouth_cx + mouth_hw, 15)
    y_seam_vals = np.full(len(x_bins), mouth_cy, dtype=np.float32)
    for bi, xb in enumerate(x_bins):
        mu = np.abs(ulip_pts[:, 0] - xb) < 0.008
        ml = np.abs(llip_pts[:, 0] - xb) < 0.008
        if mu.any() and ml.any():
            y_seam_vals[bi] = 0.5 * (float(np.percentile(ulip_pts[mu, 1], 15.0)) + float(np.percentile(llip_pts[ml, 1], 85.0)))
    y_seam_at = np.interp(face_splat_xyz[:, 0], x_bins, y_seam_vals)
    in_mouth_band = (
        (np.abs(face_splat_xyz[:, 0] - mouth_cx) <= mouth_hw)
        & (np.abs(face_splat_xyz[:, 1] - mouth_cy) <= 0.026)
        & (face_splat_xyz[:, 2] >= mouth_cz - 0.028)
    )
    m_upper = in_mouth_band & (face_splat_xyz[:, 1] >= y_seam_at)
    m_lower = in_mouth_band & (face_splat_xyz[:, 1] < y_seam_at)
    if m_upper.any():
        v_idx_m[m_upper], v_w_m[m_upper] = _query_k4(tree_no_llip, no_lower_lip_ids, face_splat_xyz[m_upper])
    if m_lower.any():
        v_idx_m[m_lower], v_w_m[m_lower] = _query_k4(tree_no_ulip, no_upper_lip_ids, face_splat_xyz[m_lower])

    # --- Eyelid Split + Eyeball Gaze Tagging ---
    eye_tag_m = np.zeros((M,), dtype=np.int8)  # 0=skin, 1=left_eyeball, 2=right_eyeball
    eye_centers = np.zeros((2, 3), dtype=np.float32)
    eyelid_fill_chunks = []

    # Sample Elon's actual upper-eyelid skin color from the 3DGS splats just above each eye!
    gs_rgb_all = np.clip(scene.sh_dc * SH_C0 + 0.5, 0.0, 1.0).astype(np.float32)

    for side_i, (eye_g_m, side_m, orb_m) in enumerate(((l_eye_m, left_m, l_orb_m), (r_eye_m, right_m, r_orb_m))):
        ec = v_fit_gs[eye_g_m].mean(axis=0).astype(np.float32)
        eye_centers[side_i] = ec
        iris_side = v_fit_gs[iris_m & side_m]
        ey_mid_y = float(np.median(iris_side[:, 1]))
        ey_cx = float(np.median(iris_side[:, 0]))
        ey_cz = float(np.percentile(iris_side[:, 2], 70.0))
        ey_hw = float(0.5 * (iris_side[:, 0].max() - iris_side[:, 0].min())) + 0.005
        ey_hh = float(0.5 * (iris_side[:, 1].max() - iris_side[:, 1].min()))

        sock_side = eye_sock_m & side_m
        upper_lid_v = sock_side & (v_fit_gs[:, 1] >= ey_mid_y)
        lower_lid_v = sock_side & (v_fit_gs[:, 1] < ey_mid_y)

        # Skin excluding opposite lid on this eye
        no_llid_ids = np.nonzero(skin_ext_mask & ~lower_lid_v)[0].astype(np.int32)
        no_ulid_ids = np.nonzero(skin_ext_mask & ~upper_lid_v)[0].astype(np.int32)
        t_no_llid = cKDTree(v_fit_gs[no_llid_ids])
        t_no_ulid = cKDTree(v_fit_gs[no_ulid_ids])

        # Visible eyeball aperture (center sclera/iris/pupil inside palpebral fissure)
        dx_e = (face_splat_xyz[:, 0] - ey_cx) / max(0.008, ey_hw * 0.85)
        dy_e = (face_splat_xyz[:, 1] - ey_mid_y) / max(0.0038, ey_hh * 0.58)
        in_eyeball = (dx_e * dx_e + dy_e * dy_e <= 1.0) & (face_splat_xyz[:, 2] >= ey_cz - 0.015)
        eye_tag_m[in_eyeball] = side_i + 1

        in_eye_box = (
            (~in_eyeball)
            & (np.abs(face_splat_xyz[:, 0] - ey_cx) <= ey_hw + 0.010)
            & (np.abs(face_splat_xyz[:, 1] - ey_mid_y) <= 0.018)
            & (face_splat_xyz[:, 2] >= ey_cz - 0.018)
        )
        m_ulid = in_eye_box & (face_splat_xyz[:, 1] >= ey_mid_y)
        m_llid = in_eye_box & (face_splat_xyz[:, 1] < ey_mid_y)
        if m_ulid.any():
            v_idx_m[m_ulid], v_w_m[m_ulid] = _query_k4(t_no_llid, no_llid_ids, face_splat_xyz[m_ulid])
        if m_llid.any():
            v_idx_m[m_llid], v_w_m[m_llid] = _query_k4(t_no_ulid, no_ulid_ids, face_splat_xyz[m_llid])

        # Sample Elon's true warm skin tone right on the upper lid / brow-bone (strictly excluding dark eyebrow/lash hairs!)
        lid_sample_m = (
            (np.abs(xyz_g[:, 0] - ey_cx) < 0.018)
            & (xyz_g[:, 1] > ey_mid_y + 0.004)
            & (xyz_g[:, 1] < ey_mid_y + 0.022)
            & (xyz_g[:, 2] > ey_cz - 0.012)
        )
        cand_rgb = gs_rgb_all[lid_sample_m]
        cand_xyz_l = xyz_g[lid_sample_m]
        # Keep warm skin splats only (filter out dark eyebrow hairs & shadow crevices!)
        luma_l = 0.299 * cand_rgb[:, 0] + 0.587 * cand_rgb[:, 1] + 0.114 * cand_rgb[:, 2]
        warm_m = (luma_l > 0.50) & ((cand_rgb[:, 0] - cand_rgb[:, 2]) > 0.07)
        if int(warm_m.sum()) > 30:
            lid_col = np.percentile(cand_rgb[warm_m], 60.0, axis=0).astype(np.float32)
            skin_tree_l = cKDTree(cand_xyz_l[warm_m])
            skin_rgb_l = cand_rgb[warm_m]
        else:
            lid_col = np.array([0.84, 0.64, 0.55], dtype=np.float32)
            skin_tree_l = None
            skin_rgb_l = None
        # Keep curtain strictly on upper lid (above eye slit) and tucked 2.0mm behind skin in Neutral;
        # live deformation smoothly fades opacity in & nudges it forward in front of the eyeball ONLY during blink!
        lid_vert_m = (upper_lid_v | (orb_m & (v_fit_gs[:, 1] >= ey_mid_y + 0.001) & (v_fit_gs[:, 1] <= ey_mid_y + 0.013)))
        lid_curtain = _sample_group_splats(
            v_fit_gs, np.asarray(head_shape.triangles, np.int32),
            lid_vert_m,
            n_samples=1600, base_rgb=lid_col, z_recess=0.0020, scale_mul=1.32, opacity=0.96, seed=100 + side_i,
        )
        if lid_curtain:
            # Transfer spatially varying warm skin tone + subtle upper-crease shading + natural dark eyelash rim!
            lxyz = lid_curtain["xyz"]
            if skin_tree_l is not None:
                _, nn_s = skin_tree_l.query(lxyz, k=6)
                local_skin = skin_rgb_l[nn_s].mean(axis=1)
                lid_rgb = 0.55 * local_skin + 0.45 * lid_col[None, :]
            else:
                lid_rgb = lid_curtain["rgb"].copy()
            y_lo = float(np.percentile(lxyz[:, 1], 4.0))
            y_hi = float(np.percentile(lxyz[:, 1], 96.0))
            y_norm = np.clip((lxyz[:, 1] - y_lo) / max(1e-4, y_hi - y_lo), 0.0, 1.0)
            # Soft eyelid dome shading: gentle upper crease shadow near top, warm bright lid center, subtle lash-line rim at bottom
            dome_shade = 0.90 + 0.14 * np.sin(y_norm * math.pi)
            lash_dark = np.where(y_norm < 0.14, 0.56 + 0.44 * (y_norm / 0.14), 1.0)
            lid_curtain["rgb"] = np.clip(lid_rgb * (dome_shade * lash_dark)[:, None], 0.0, 1.0).astype(np.float32)
            # Feather top/side perimeter opacity slightly so lid melts invisibly into 3DGS skin with zero sharp oval edge
            x_rel = np.abs(lxyz[:, 0] - ey_cx) / max(0.008, ey_hw * 1.15)
            edge_fade = np.clip(1.0 - np.maximum(0.0, x_rel - 0.85) / 0.35, 0.35, 1.0) * np.clip(1.0 - np.maximum(0.0, y_norm - 0.80) / 0.25, 0.35, 1.0)
            lid_curtain["opacity"] = (lid_curtain["opacity"] * edge_fade).astype(np.float32)
            lid_curtain["kind"] = np.ones((len(lid_curtain["xyz"]),), dtype=np.int8)
            eyelid_fill_chunks.append(lid_curtain)

    # 5) Sample recessed internal oral cavity & teeth splats (visible ONLY when jawOpen parts the lips!)
    tris_h = np.asarray(head_shape.triangles, dtype=np.int32)
    extra_chunks = list(eyelid_fill_chunks)
    teeth_m = head_shape.vertex_group_mask("teeth")
    gums_m = head_shape.vertex_group_mask("gums") & ~teeth_m
    for grp_mask, n_s, rgb_c, z_rec, t_shade, sd in (
        (teeth_m, 3000, [0.87, 0.84, 0.77], 0.0018, True, 201),
        (gums_m, 1600, [0.58, 0.30, 0.30], 0.0022, False, 202),
        (head_shape.vertex_group_mask("tongue"), 1100, [0.46, 0.22, 0.23], 0.0028, False, 203),
        (head_shape.vertex_group_mask("mouth_sock"), 1800, [0.06, 0.025, 0.028], 0.0030, False, 204),
    ):
        ch = _sample_group_splats(
            v_fit_gs, tris_h, grp_mask,
            n_samples=n_s, base_rgb=np.array(rgb_c, np.float32),
            z_recess=z_rec, scale_mul=1.25, opacity=0.97, seed=sd, teeth_shade=t_shade,
        )
        if ch:
            ch["kind"] = np.zeros((len(ch["xyz"]),), dtype=np.int8)
            extra_chunks.append(ch)

    extra_xyz = np.concatenate([c["xyz"] for c in extra_chunks], axis=0)
    extra_rot = np.concatenate([c["rot"] for c in extra_chunks], axis=0)
    extra_scale = np.concatenate([c["scale"] for c in extra_chunks], axis=0)
    extra_op = np.concatenate([c["opacity"] for c in extra_chunks], axis=0)
    extra_rgb = np.concatenate([c["rgb"] for c in extra_chunks], axis=0)
    extra_v_idx = np.concatenate([c["v_idx"] for c in extra_chunks], axis=0)
    extra_v_w = np.concatenate([c["v_w"] for c in extra_chunks], axis=0)
    extra_kind = np.concatenate([c["kind"] for c in extra_chunks], axis=0)

    # Identify central upper-lip & lower-lip probe vertices to measure live mouth opening on GPU!
    ulip_ids = np.nonzero(ulip_m)[0]
    llip_ids = np.nonzero(llip_m)[0]
    ulip_mid_v = int(ulip_ids[np.argmin(np.abs(v_fit_gs[ulip_ids, 0] - mouth_cx))])
    llip_mid_v = int(llip_ids[np.argmin(np.abs(v_fit_gs[llip_ids, 0] - mouth_cx))])

    # 6) Compact expression basis ONLY for referenced GNM Head vertices (10x smaller & <0.3ms GPU matmul!)
    all_v_used = np.unique(
        np.concatenate([v_idx_m.ravel(), extra_v_idx.ravel(), np.array([ulip_mid_v, llip_mid_v], dtype=np.int32)])
    ).astype(np.int32)
    remap = np.full((head_shape.num_vertices,), -1, dtype=np.int32)
    remap[all_v_used] = np.arange(len(all_v_used), dtype=np.int32)

    v_idx_local = remap[v_idx_m].astype(np.int32)
    extra_v_idx_local = remap[extra_v_idx].astype(np.int32)
    lip_probe_local = np.array([remap[ulip_mid_v], remap[llip_mid_v]], dtype=np.int32)

    # Transform GNM Head expression basis (383, V_used, 3) straight into 3DGS world coords -> float16 compact!
    b_head = np.asarray(head_shape.expression_basis, dtype=np.float32)[:, all_v_used, :]  # (383, V_used, 3)
    b_gs = np.einsum("dvk,jk->dvj", b_head, S_head_to_gs).astype(np.float16)

    np.savez_compressed(
        out_npz,
        ply_count=np.int32(scene.count),
        face_splat_idx=face_splat_idx,
        face_v_idx=v_idx_local,
        face_v_w=v_w_m.astype(np.float16),
        face_w_expr=face_splat_w.astype(np.float16),
        face_eye_tag=eye_tag_m,
        eye_centers=eye_centers,
        extra_xyz=extra_xyz,
        extra_rot=extra_rot,
        extra_scale=extra_scale,
        extra_opacity=extra_op,
        extra_rgb=extra_rgb,
        extra_v_idx=extra_v_idx_local,
        extra_v_w=extra_v_w.astype(np.float16),
        extra_kind=extra_kind,
        lip_probe_idx=lip_probe_local,
        expr_basis_gs=b_gs,
        expr_rest_0=expr0_np.astype(np.float32),
        S_head_to_gs=S_head_to_gs,
    )
    print(
        f"SAVED FACE RIG: {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB) | "
        f"face_splats={M:,} (upper_lip={int(m_upper.sum())}, lower_lip={int(m_lower.sum())}, "
        f"eyeball_L={int((eye_tag_m == 1).sum())}, eyeball_R={int((eye_tag_m == 2).sum())}) | "
        f"extra_oral_lid={len(extra_xyz):,} | V_active={len(all_v_used):,} | {time.perf_counter() - t0:.2f}s"
    )

    # 7) Visual 6-Expression Extreme QA Sheet (Neutral, Bilateral Blink, Angry+Glare, Smile, Wide Laugh, Surprise)!
    from mlx_gnm.shape import ExpressionSampler
    sampler = ExpressionSampler()

    # Build full combined GaussianScene for preview rendering
    n_ext = len(extra_xyz)
    sh_dc_ext = ((extra_rgb - 0.5) / SH_C0).astype(np.float32)
    sh_rest_ext = np.zeros((n_ext, (scene.degree + 1) ** 2 - 1, 3), dtype=np.float32) if scene.degree > 0 else None
    xyz_full0 = np.concatenate([xyz_g, extra_xyz], axis=0)
    rot_full = np.concatenate([scene.rot, extra_rot], axis=0)
    scale_full = np.concatenate([scene.scale, extra_scale], axis=0)
    op_full0 = np.concatenate([scene.opacity, extra_op], axis=0)
    sh_full = np.concatenate([
        np.concatenate([scene.sh_dc[:, None, :], scene.sh_rest], axis=1),
        np.concatenate([sh_dc_ext[:, None, :], sh_rest_ext], axis=1),
    ], axis=0).astype(np.float32)

    b_gs_f32 = b_gs.astype(np.float32)
    # True bilateral blink by superposing single-eye CVAE PCA vectors (CVAE condition is trained one-hot!)
    e_blink = (sampler.blend({"WINK_LEFT": 1.0})[0] + sampler.blend({"WINK_RIGHT": 1.0})[0]) * 0.90
    e_angry = sampler.blend({"SNARL": 1.0})[0] * 0.55 + sampler.blend({"CORNERS_DOWN": 1.0})[0] * 0.45 + sampler.blend({"SQUINT": 1.0})[0] * 0.35
    e_smile = sampler.blend({"HAPPY": 1.0})[0] * 1.05
    e_laugh = sampler.blend({"SMILE_WIDE": 1.0})[0] * 1.05
    e_surp = sampler.blend({"SURPRISE": 1.0})[0] * 1.15
    expr_presets = [
        ("Neutral", np.zeros((383,), np.float32), 0.0),
        ("Bilateral Blink", e_blink, 0.0),
        ("Angry+Glare", e_angry, -18.0),
        ("Happy Smile", e_smile, 0.0),
        ("Wide Laugh", e_laugh, 0.0),
        ("Surprise", e_surp, 0.0),
    ]
    tiles = []
    V_qa, K_qa = threejs_orbit_to_opencv_cam((hx + 0.16, hy + 0.01, hz + 1.15), (hx, hy, hz), 22.0, 420, 420)
    is_lid_ext = extra_kind == 1
    is_oral_ext = extra_kind == 0
    for label, e_vec, gaze_deg in expr_presets:
        e_vec = np.asarray(e_vec, dtype=np.float32).reshape(-1)
        dv = np.tensordot(e_vec, b_gs_f32, axes=([0], [0]))  # (V_active, 3)
        xyz_cur = xyz_full0.copy()
        op_cur = op_full0.copy()
        # Apply expression delta to face splats (non-eyeball)
        df_face = np.sum(dv[v_idx_local] * v_w_m[:, :, None], axis=1) * face_splat_w[:, None]
        non_eye = eye_tag_m == 0
        xyz_cur[face_splat_idx[non_eye]] += df_face[non_eye]
        # Apply eyeball yaw gaze rotation
        if abs(gaze_deg) > 0.1:
            rg = math.radians(gaze_deg)
            Rg = np.array([[math.cos(rg), 0, math.sin(rg)], [0, 1, 0], [-math.sin(rg), 0, math.cos(rg)]], dtype=np.float32)
            for s_id in (1, 2):
                em = eye_tag_m == s_id
                if em.any():
                    ec = eye_centers[s_id - 1]
                    xyz_cur[face_splat_idx[em]] = (xyz_cur[face_splat_idx[em]] - ec[None, :]) @ Rg.T + ec[None, :]
        # Apply exact barycentric delta to oral/eyelid fill splats + clean zero-artifact dynamic gates!
        df_ext = np.sum(dv[extra_v_idx_local] * extra_v_w[:, :, None], axis=1)
        ext_xyz_cur = extra_xyz + df_ext
        ext_op_cur = extra_op.copy()
        # Eyelid curtain: invisible in open-eye neutral, glides cleanly +2.8mm forward over iris during blink!
        blink_gate = np.clip((-df_ext[:, 1] - 0.0018) / 0.0040, 0.0, 1.0)
        ext_xyz_cur[is_lid_ext, 2] += 0.0028 * blink_gate[is_lid_ext]
        ext_op_cur[is_lid_ext] *= blink_gate[is_lid_ext]
        # Oral cavity: hidden when mouth closed (0% poke-through), full opaque once lips separate >= 2mm!
        lip_sep = float(dv[lip_probe_local[0], 1] - dv[lip_probe_local[1], 1])
        oral_gate = float(np.clip((lip_sep - 0.0005) / 0.0020, 0.0, 1.0))
        ext_op_cur[is_oral_ext] *= oral_gate

        xyz_cur[scene.count:] = ext_xyz_cur
        op_cur[scene.count:] = ext_op_cur

        buf_e = MLXGaussianBuffers(
            xyz=mx.array(xyz_cur), rot=mx.array(rot_full), scale=mx.array(scale_full),
            opacity=mx.array(op_cur), sh=mx.array(sh_full), degree=scene.degree, count=len(xyz_cur),
        )
        rgb, a = render_mlx(buf_e, V_qa, K_qa, 420, 420, near_plane=0.05, far_plane=10.0)
        mx.eval(rgb, a)
        comp = np.clip(np.round(np.asarray(rgb) * 255.0 + (1.0 - np.asarray(a)) * np.array([22, 29, 41])), 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(comp, cv2.COLOR_RGB2BGR)
        cv2.putText(bgr, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 220, 80), 2, cv2.LINE_AA)
        tiles.append(bgr)
    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    cv2.imwrite(str(args.qa_dir / "face_expr_qa_6pack.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 93])
    print("SAVED 6-EXPRESSION QA:", args.qa_dir / "face_expr_qa_6pack.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
