#!/usr/bin/env python3
"""One-time cross-topology rest-pose registration: MHR (18,439) <-> GNM Body (37,105).

Steps:
  1. Extracts MHR rest-pose mesh & 127 joints from local `sam-3d-body-dinov3-bf16`
     (in `mlx-mannequin/.venv` subprocess, or cached rest-pose `.npz`).
  2. Fits GNM Body (identity + bone-aligned rest pose) to MHR's rest pose using:
     - All 58 exact 1-to-1 semantic 3D joints (hips, spine, neck, head, eyes, shoulders,
       arms, elbows, wrists, ALL 40 finger joints, hips, knees, ankles, toes!)
     - Bidirectional 3D surface Chamfer on exterior skin vertices
     so GNM Body's slightly different A-pose arms/hands/elbows & torso align tightly onto
     MHR's rest pose (target median < 5 mm!).
  3. Projects every GNM `skin_exterior` vertex (`30,744` verts) onto the closest MHR
     triangle with **part-aware gating** (left_hand only matches MHR left-hand region,
     right_hand -> right-hand, head -> head, body -> body, eliminating cross-finger or
     hand-to-hip bleed!).
  4. Saves `artifacts/mhr_to_gnm_correspondence.npz` and optionally renders a
     visual sanity check on danced frames `0, 224, 447` from `--mhr-seq`!
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time

import cv2
import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from scipy.spatial import cKDTree

from mlx_gnm.mocap.correspondence import (
    DEFAULT_CORRESPONDENCE_PATH,
    GNM_TO_MHR_JOINT_PAIRS,
    MHRToGNMCorrespondence,
    closest_point_on_triangles_batch,
    mhr_to_gnm_world,
)
from mlx_gnm.shape.gnm_mlx import GNMShapeMLX, JointRotationFrame

REPO_ROOT = Path(__file__).resolve().parents[1]
MANNEQUIN_ROOT = Path(os.environ.get("MLX_MANNEQUIN_ROOT", str(Path.home() / "mlx-mannequin")))
MANNEQUIN_PYTHON = MANNEQUIN_ROOT / ".venv" / "bin" / "python"
MANNEQUIN_MODEL_DIR = MANNEQUIN_ROOT / "models" / "sam-3d-body-dinov3-bf16"
MHR_REST_CACHE = REPO_ROOT / "artifacts" / "mhr_rest_pose.npz"


def _extract_mhr_rest_pose() -> dict[str, np.ndarray]:
    if MHR_REST_CACHE.exists():
        d = np.load(MHR_REST_CACHE)
        return {k: d[k] for k in d.files}
    MHR_REST_CACHE.parent.mkdir(parents=True, exist_ok=True)
    script = f"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, {str(MANNEQUIN_ROOT)!r})
from mannequin_mlx.infer import SAM3DBodyMLX

eng = SAM3DBodyMLX(Path({str(MANNEQUIN_MODEL_DIR)!r}))
res = eng.reskin(np.zeros(45, np.float32), np.zeros(204, np.float32), np.zeros(72, np.float32))
flip = np.array([1.0, -1.0, -1.0], np.float32)
np.savez_compressed(
    {str(MHR_REST_CACHE)!r},
    vertices=(res["pred_vertices"] * flip).astype(np.float32),
    joints=(res["pred_joint_coords"] * flip).astype(np.float32),
    keypoints=(res["pred_keypoints_3d"] * flip).astype(np.float32),
    faces=eng.faces.astype(np.int32),
)
print("Saved MHR rest pose:", res["pred_vertices"].shape)
"""
    subprocess.run([str(MANNEQUIN_PYTHON), "-c", script], check=True)
    d = np.load(MHR_REST_CACHE)
    return {k: d[k] for k in d.files}


def _chamfer_3d(a: mx.array, b: mx.array) -> mx.array:
    a2 = mx.sum(a * a, axis=-1, keepdims=True)
    b2 = mx.sum(b * b, axis=-1, keepdims=True).T
    d2 = mx.maximum(a2 + b2 - 2.0 * (a @ b.T), 0.0)
    return 0.5 * (mx.mean(mx.sqrt(mx.min(d2, axis=1) + 1e-8)) + mx.mean(mx.sqrt(mx.min(d2, axis=0) + 1e-8)))


def _project_part_to_mhr(
    gnm_pts: np.ndarray,
    mhr_verts: np.ndarray,
    mhr_faces: np.ndarray,
    candidate_face_mask: np.ndarray,
    k_cand: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project a subset of GNM vertices onto candidate MHR faces using exact Voronoi triangle projection."""
    cand_faces_idx = np.nonzero(candidate_face_mask)[0].astype(np.int32)
    cand_faces = mhr_faces[cand_faces_idx]
    v0 = mhr_verts[cand_faces[:, 0]]
    v1 = mhr_verts[cand_faces[:, 1]]
    v2 = mhr_verts[cand_faces[:, 2]]
    centroids = (v0 + v1 + v2) * (1.0 / 3.0)

    tree = cKDTree(centroids)
    _, nn = tree.query(gnm_pts, k=min(k_cand, len(centroids)))
    if nn.ndim == 1:
        nn = nn[:, None]

    tri_idx = cand_faces_idx[nn]
    best_tri, best_bary, best_dist = closest_point_on_triangles_batch(
        gnm_pts, v0[nn], v1[nn], v2[nn], tri_idx
    )
    return best_tri, best_bary, best_dist


def main() -> None:
    t0 = time.perf_counter()
    mhr_rest = _extract_mhr_rest_pose()
    mhr_v = mhr_rest["vertices"]  # (18439, 3) GNM world coords
    mhr_j = mhr_rest["joints"]    # (127, 3)
    mhr_f = mhr_rest["faces"]     # (36874, 3)

    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    skin_ext_mask = body.vertex_group_mask("skin_exterior")
    # Exclude mouth_sock & eye_sockets explicitly so every mapped vertex is pure exterior skin
    skin_ext_mask &= ~body.vertex_group_mask("mouth_sock", "eye_sockets", "teeth", "gums", "tongue")
    skin_idx = np.nonzero(skin_ext_mask)[0].astype(np.int32)
    print(f"[corr] Exterior skin vertices to map: {len(skin_idx)} / {body.num_vertices}")

    # Step 1: Align GNM Body rest pose onto MHR rest pose using all 58 semantic joints + skin Chamfer
    gnm_j_ids = mx.array([p[0] for p in GNM_TO_MHR_JOINT_PAIRS], dtype=mx.int32)
    mhr_j_tgt = mx.array(np.stack([mhr_j[p[1]] for p in GNM_TO_MHR_JOINT_PAIRS], axis=0))
    j_weights = mx.array(np.array([p[2] for p in GNM_TO_MHR_JOINT_PAIRS], dtype=np.float32))

    rng = np.random.default_rng(42)
    sub_gnm_idx = mx.array(np.sort(rng.choice(skin_idx, size=2048, replace=False)), dtype=mx.int32)
    sub_mhr_pts = mx.array(mhr_v[np.sort(rng.choice(len(mhr_v), size=2048, replace=False))])
    skel_map = body.skeletal_pca_mapping
    k_skel = int(skel_map.shape[0])
    n_surf = body.identity_dim - k_skel

    params = {
        "z_skel": mx.zeros((k_skel,), dtype=mx.float32),
        "surf": mx.zeros((n_surf,), dtype=mx.float32),
        "rot": mx.zeros((64, 3), dtype=mx.float32),
        "tr": mx.zeros((3,), dtype=mx.float32),
    }

    def loss_fn(p, surf_w: float):
        ident = mx.concatenate([p["z_skel"] @ skel_map, p["surf"]], axis=-1)
        j_bind = body.joint_positions_bind_pose(ident)
        tfs = body.joint_transforms_world(j_bind, p["rot"], p["tr"])
        j_pred = mx.take(tfs[:, :3, 3], gnm_j_ids, axis=0)
        j_diff = j_pred - mhr_j_tgt
        j_loss = mx.sum(j_weights * mx.sqrt(mx.sum(j_diff * j_diff, axis=-1) + 1e-8)) / mx.sum(j_weights)

        verts = body(ident, None, p["rot"], p["tr"])
        c_loss = _chamfer_3d(mx.take(verts, sub_gnm_idx, axis=0), sub_mhr_pts)

        reg = (
            0.002 * mx.mean(p["z_skel"] ** 2)
            + 0.003 * mx.mean(p["surf"] ** 2)
            + 0.002 * mx.mean(p["rot"] ** 2)
        )
        return 2.0 * j_loss + surf_w * c_loss + reg

    # Phase 1a: joint-led alignment (puts arms, elbows, wrists, and ALL 40 finger joints in exact position!)
    opt1 = optim.Adam(learning_rate=0.04)
    vg1 = mx.value_and_grad(lambda p: loss_fn(p, 0.35))
    for step in range(200):
        l, g = vg1(params)
        params = opt1.apply_gradients(g, params)
        mx.eval(params, opt1.state)

    # Phase 1b: tighten surface fit
    opt2 = optim.Adam(learning_rate=0.015)
    vg2 = mx.value_and_grad(lambda p: loss_fn(p, 1.5))
    for step in range(200):
        l, g = vg2(params)
        params = opt2.apply_gradients(g, params)
        mx.eval(params, opt2.state)

    ident_aligned = mx.concatenate([params["z_skel"] @ skel_map, params["surf"]], axis=-1)
    gnm_aligned_v = np.asarray(body(ident_aligned, None, params["rot"], params["tr"]), dtype=np.float32)
    j_bind = body.joint_positions_bind_pose(ident_aligned)
    j_aligned = np.asarray(body.joint_transforms_world(j_bind, params["rot"], params["tr"])[:, :3, 3])
    j_errs_mm = np.linalg.norm(j_aligned[[p[0] for p in GNM_TO_MHR_JOINT_PAIRS]] - np.asarray(mhr_j_tgt), axis=-1) * 1000.0
    print(f"[corr] Rest-pose alignment done in {(time.perf_counter()-t0):.2f}s: "
          f"58-joint median={np.median(j_errs_mm):.1f} mm, mean={np.mean(j_errs_mm):.1f} mm")

    # Step 2: Part-aware exact Voronoi projection of every GNM skin_exterior vertex onto MHR triangles!
    # Partition MHR faces coarsely by spatial region around aligned rest pose so left/right hands
    # and fingers NEVER accidentally project onto torso or opposite fingers!
    face_cent = (mhr_v[mhr_f[:, 0]] + mhr_v[mhr_f[:, 1]] + mhr_v[mhr_f[:, 2]]) * (1.0 / 3.0)
    lh_wrist = mhr_j[78]
    rh_wrist = mhr_j[42]
    neck_pos = mhr_j[110]

    mhr_f_lh = (face_cent[:, 0] > lh_wrist[0] - 0.06) & (np.linalg.norm(face_cent - lh_wrist[None, :], axis=-1) < 0.28)
    mhr_f_rh = (face_cent[:, 0] < rh_wrist[0] + 0.06) & (np.linalg.norm(face_cent - rh_wrist[None, :], axis=-1) < 0.28)
    mhr_f_head = face_cent[:, 1] > neck_pos[1] - 0.08
    mhr_f_body = ~(mhr_f_lh | mhr_f_rh)

    # Identify GNM semantic part masks among skin_idx
    g_lh = body.vertex_group_mask("left_hand")[skin_idx]
    g_rh = body.vertex_group_mask("right_hand")[skin_idx]
    g_head = body.vertex_group_mask("head")[skin_idx] & ~(g_lh | g_rh)
    g_body = ~(g_lh | g_rh | g_head)

    M = len(skin_idx)
    best_tri = np.zeros((M,), dtype=np.int32)
    best_bary = np.zeros((M, 3), dtype=np.float32)
    best_dist = np.zeros((M,), dtype=np.float32)

    gnm_skin_pts = gnm_aligned_v[skin_idx]
    for label, g_mask, f_mask in (
        ("left_hand", g_lh, mhr_f_lh),
        ("right_hand", g_rh, mhr_f_rh),
        ("head", g_head, mhr_f_head),
        ("body", g_body, mhr_f_body),
    ):
        pts = gnm_skin_pts[g_mask]
        bt, bb, bd = _project_part_to_mhr(pts, mhr_v, mhr_f, f_mask, k_cand=28)
        best_tri[g_mask] = bt
        best_bary[g_mask] = bb
        best_dist[g_mask] = bd
        print(f"  part {label:11s}: {len(pts):5d} verts | median={np.median(bd)*1000:.2f} mm | p95={np.percentile(bd,95)*1000:.2f} mm")

    # Assign higher optimization weight to hands (detail) & face/body silhouette
    v_weights = np.ones((M,), dtype=np.float32)
    v_weights[g_lh | g_rh] = 2.4
    v_weights[g_head] = 1.4
    # Downweight extreme boundary outliers (> 2.5 cm rest residual)
    v_weights = np.where(best_dist < 0.025, v_weights, 0.15).astype(np.float32)

    mhr_face_v_indices = mhr_f[best_tri].astype(np.int32)
    corr = MHRToGNMCorrespondence(
        gnm_vertex_indices=skin_idx,
        mhr_face_v_indices=mhr_face_v_indices,
        bary_weights=best_bary,
        vertex_weights=v_weights,
        rest_residual_m=best_dist,
        rest_median_mm=float(np.median(best_dist) * 1000.0),
        rest_p95_mm=float(np.percentile(best_dist, 95) * 1000.0),
    )
    saved = corr.save(DEFAULT_CORRESPONDENCE_PATH)
    print(f"[corr] Saved {saved} ({saved.stat().st_size/1e6:.2f} MB) | "
          f"ALL median={corr.rest_median_mm:.2f} mm, p95={corr.rest_p95_mm:.2f} mm")

    # Step 3: Optional visual sanity check — set MLX_GNM_QA_MHR_SEQ to transfer danced frames (0, 224, 447)
    mhr_seq_env = os.environ.get("MLX_GNM_QA_MHR_SEQ", "").strip()
    mhr_seq_p = Path(mhr_seq_env) if mhr_seq_env else None
    if mhr_seq_p is not None and mhr_seq_p.exists():
        mhr_seq = np.load(mhr_seq_p)["track0_vertices"]
        panels = []
        for fidx in (0, 224, 447):
            vm = mhr_to_gnm_world(mhr_seq[fidx])
            vg_tgt = corr.transfer_numpy(vm)  # (30744, 3)
            # Draw side-by-side MHR (left) vs Transferred GNM skin targets (right)
            c = vm.mean(axis=0)
            sz = 420
            img = np.full((sz, sz * 2, 3), 20, dtype=np.uint8)
            for k, (pts, col) in enumerate([(vm, (90, 230, 110)), (vg_tgt, (240, 200, 70))]):
                vp = pts - c
                u = np.round(sz * 0.5 + vp[:, 0] * (sz * 0.55)).astype(np.int32) + k * sz
                vv = np.round(sz * 0.52 - vp[:, 1] * (sz * 0.55)).astype(np.int32)
                ok = (u >= k * sz) & (u < (k + 1) * sz) & (vv >= 0) & (vv < sz)
                img[vv[ok], u[ok]] = col
            cv2.putText(img, f"f={fidx} MHR (18K) vs GNM-Mapped Targets (30K)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230,230,230), 1)
            panels.append(img)
        strip = np.concatenate(panels, axis=0)
        qa_out = REPO_ROOT / "artifacts" / "mhr_to_gnm_correspondence_qa.png"
        cv2.imwrite(str(qa_out), strip)
        print(f"[corr] Saved visual transfer QA strip: {qa_out}")


if __name__ == "__main__":
    main()
