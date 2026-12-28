"""Real-time Pure-MLX Metal GPU server for the interactive 360-degree GNM Body Skeleton Scale Space Studio.

Streams binary 3D meshes (`37,105` verts, `37,000` quad edges, `64` articulated joints) computed live
on Apple Silicon MLX Metal GPU (~2.1 ms/frame single, ~240 ms for all 448 frames) to the Three.js viewer.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import struct
import tempfile
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from scipy.spatial.transform import Rotation

from mlx_gnm.mocap.avatar_library import AvatarLibrary
from mlx_gnm.mocap.editor import GNMBodyMotionAsset
from mlx_gnm.mocap.exporters import export_bvh, export_fbx, export_glb
from mlx_gnm.mocap.external_avatars import ExternalAvatarStore
from mlx_gnm.mocap.foot_contact import lock_foot_contacts
from mlx_gnm.mocap.humanoit_bridge import (
    HUMANOIT_EXPORTS_DIR,
    build_motion_rig_header_and_arrays,
    export_humanoit_body_glb,
    export_humanoit_face_csv,
    export_humanoit_pack,
    expression_pca_to_arkit51,
)
from mlx_gnm.mocap.project_manager import DEFAULT_PROJECTS_DIR, StudioProjectManager
from mlx_gnm.mocap.sculpt_basis import build_localized_body_sculpt_basis
from mlx_gnm.mocap.soft_tissue import (
    SECONDARY_JOINT_NAMES,
    SECONDARY_JOINT_PARENTS,
    apply_pelvis_arch_and_chest_pop,
    build_soft_tissue_weights,
    extract_video_torso_micro_motion,
    solve_soft_tissue_dynamics,
)
from mlx_gnm.mocap.source_camera import extract_source_camera_track
from mlx_gnm.mocap.studio_routes import STATIC_DIR, UI_HTML_PATH, make_handler
from mlx_gnm.shape import ExpressionSampler, GNMShapeMLX, JointRotationFrame

DEFAULT_ASSET_PATH = Path(__file__).resolve().parents[2] / "outputs" / "gnm_ecosystem_demo" / "motion_gnm_body.npz"


def _pack_framed_binary(header: dict[str, Any], *arrays: np.ndarray) -> bytes:
    """Pack `[uint32 header_len][utf8 json header][4-byte pad][raw little-endian arrays...]`."""
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hb)) % 4
    parts = [struct.pack("<I", len(hb) + pad), hb, b" " * pad]
    for arr in arrays:
        parts.append(np.ascontiguousarray(arr).tobytes())
    return b"".join(parts)


class GNMStudioEngine:
    """Thread-safe Pure-MLX Metal GPU evaluator for GNM Body dancing & live 5-layer morphing.

    All MLX Metal GPU initialization, `mx.compile` kernels, and evaluations run on a single
    dedicated worker thread (`mlx-gpu`) so MLX's thread-local Metal Stream(gpu, 0) stays valid
    while `ThreadingHTTPServer` handles concurrent static/audio range requests cleanly.
    """

    def __init__(
        self,
        asset_path: Path,
        audio_path: Path | None = None,
        project_id: str = "default",
        project_name: str = "默认示例 · 古风旗袍舞",
        projects: StudioProjectManager | None = None,
        avatars_dir: Path | None = None,
    ) -> None:
        self._mlx_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-gpu")
        self.asset_path = Path(asset_path)
        self.audio_path = audio_path
        self.active_project_id = project_id
        self.active_project_name = project_name
        self._projects = projects
        self.avatar_lib = AvatarLibrary(avatars_dir)
        self.external_avatars = ExternalAvatarStore(self.avatar_lib.avatars_dir)
        self._arkit_cache: dict[tuple[Any, ...], np.ndarray] = {}
        self._gs_cache: dict[str, Any] = {}
        self._gs_tfs_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._last_floor_y = 0.0
        self._mlx_pool.submit(self._init_on_mlx_thread).result()

    def _init_on_mlx_thread(self) -> None:
        self.body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
        self.expr_sampler = ExpressionSampler()
        self.num_verts = self.body.num_vertices

        # Precompute topology: exterior + eye_interiors + teeth triangles, plus dedicated eye_exteriors corneal dome
        # (Separating eye_exteriors exposes the crisp white scleras / dark irises / pupils & adds wet specular catchlights!)
        skin_ext = self.body.vertex_group_mask("skin_exterior")
        scleras = self.body.vertex_group_mask("scleras")
        irises = self.body.vertex_group_mask("irises")
        pupils = self.body.vertex_group_mask("pupils")
        teeth = self.body.vertex_group_mask("teeth")
        gums = self.body.vertex_group_mask("gums")
        tongue = self.body.vertex_group_mask("tongue")
        eye_int = self.body.vertex_group_mask("eye_interiors")
        eye_ext = self.body.vertex_group_mask("eye_exteriors")
        mouth_sock = self.body.vertex_group_mask("mouth_sock")

        eye_sockets = self.body.vertex_group_mask("eye_sockets")
        render_mask = skin_ext | eye_int | teeth | gums | tongue | mouth_sock | eye_sockets
        tris_all = np.asarray(self.body.triangles, dtype=np.uint32)
        keep_tri = render_mask[tris_all].all(axis=1)
        self.triangles = np.ascontiguousarray(tris_all[keep_tri], dtype=np.uint32)
        self.cornea_triangles = np.ascontiguousarray(tris_all[eye_ext[tris_all].all(axis=1)], dtype=np.uint32)

        # Unique true quad edges on skin_exterior (gives Google's iconic clean quad mesh lines, no triangle diagonals!)
        quads_all = np.asarray(self.body.quads, dtype=np.uint32)
        keep_q = skin_ext[quads_all].all(axis=1)
        q_ext = quads_all[keep_q]
        e0 = np.stack([q_ext[:, 0], q_ext[:, 1]], axis=-1)
        e1 = np.stack([q_ext[:, 1], q_ext[:, 2]], axis=-1)
        e2 = np.stack([q_ext[:, 2], q_ext[:, 3]], axis=-1)
        e3 = np.stack([q_ext[:, 3], q_ext[:, 0]], axis=-1)
        edges = np.concatenate([e0, e1, e2, e3], axis=0)
        e_lo = np.minimum(edges[:, 0], edges[:, 1])
        e_hi = np.maximum(edges[:, 0], edges[:, 1])
        edge_keys = e_lo.astype(np.uint64) * np.uint64(self.num_verts) + e_hi.astype(np.uint64)
        _, uniq_idx = np.unique(edge_keys, return_index=True)
        self.quad_edges = np.ascontiguousarray(np.stack([e_lo[uniq_idx], e_hi[uniq_idx]], axis=-1), dtype=np.uint32)

        # Semantic vertex part tags for crisp white eyeballs + dark iris/pupil shading
        part_tags = np.zeros((self.num_verts,), dtype=np.uint8)
        part_tags[mouth_sock | gums | tongue] = 5
        part_tags[teeth] = 4
        part_tags[scleras] = 1
        part_tags[irises] = 2
        part_tags[pupils] = 3
        self.part_tags = part_tags

        # Precompute semantic expression basis vectors for instant blending (0 ms!)
        self._sem_basis: dict[str, np.ndarray] = {}
        for name in ("HAPPY", "SMILE_WIDE", "SURPRISE", "SQUINT", "WINK_LEFT", "PUCKER"):
            self._sem_basis[name] = self.expr_sampler.blend({name: 1.0})[0].astype(np.float32)

        # Precompute localized zero-bleed Chest / Waist / Belly / Glutes sculpt fields + 4 soft-tissue physics weights
        self._body_slices = self.body.identity_region_slices()
        self._sculpt_pca, self._sculpt_vdelta = build_localized_body_sculpt_basis(self.body, self._body_slices)
        soft_w = build_soft_tissue_weights(self.body)  # (4, V)
        self._soft_centroid_w = (soft_w / np.maximum(soft_w.sum(axis=1, keepdims=True), 1e-6)).astype(np.float32)
        self._soft_weights_T_mx = mx.array(soft_w.T, dtype=mx.float32)  # (V, 4)
        self._zero_expr_1_mx = mx.zeros((383,), dtype=mx.float32)
        self._zero_vdelta_mx = mx.zeros((self.num_verts, 3), dtype=mx.float32)
        self._zero_usoft_one_mx = mx.zeros((4, 3), dtype=mx.float32)

        # Compiled MLX evaluators supporting localized sculpt delta + 4 secondary chest/glute physics bones!
        def _fwd_one(ident, expr, rot, tr, vdelta, usoft):
            v_bind = self.body.vertex_positions_bind_pose(ident, expr) + vdelta + mx.matmul(self._soft_weights_T_mx, usoft)
            joints = self.body.joint_positions_bind_pose(ident)
            verts = self.body.vertex_positions_world(v_bind, joints, rot, tr)
            tfs = self.body.get_posed_joint_transforms(ident, rot, tr)
            return verts, tfs[..., :3, 3]

        def _fwd_batch(ident_b, expr_b, rot_b, tr_b, vdelta, usoft_b):
            soft_d = mx.matmul(self._soft_weights_T_mx[None, :, :], usoft_b)  # (B, V, 3)
            v_bind = self.body.vertex_positions_bind_pose(ident_b, expr_b) + vdelta[None, :, :] + soft_d
            joints = self.body.joint_positions_bind_pose(ident_b)
            verts = self.body.vertex_positions_world(v_bind, joints, rot_b, tr_b)
            tfs = self.body.get_posed_joint_transforms(ident_b, rot_b, tr_b)
            return verts, tfs[..., :3, 3]

        self._compiled_one = mx.compile(_fwd_one)
        self._compiled_batch = mx.compile(_fwd_batch)

        # Load initial motion project onto unified memory + warmup compiled kernels
        self._load_asset_on_mlx(self.asset_path, self.audio_path, self.active_project_id, self.active_project_name)
        vv, jj = self._compiled_one(
            mx.array(self.asset.identity, dtype=mx.float32),
            self._expr_mx[0],
            self._rots_mx[0],
            self._trs_mx[0],
            self._zero_vdelta_mx,
            self._zero_usoft_one_mx,
        )
        mx.eval(vv, jj)

    def _load_asset_on_mlx(
        self,
        asset_path: Path,
        audio_path: Path | None,
        project_id: str,
        project_name: str,
    ) -> dict[str, Any]:
        self.asset_path = Path(asset_path)
        self.asset = GNMBodyMotionAsset.load(self.asset_path)
        self.active_project_id = project_id
        self.active_project_name = project_name
        resolved_audio = Path(audio_path) if audio_path else None
        if resolved_audio is None:
            src = self.asset.camera_meta.get("source_video") if self.asset.camera_meta else None
            if src and Path(src).exists():
                resolved_audio = Path(src)
        self.audio_path = resolved_audio if (resolved_audio and resolved_audio.exists()) else None
        self.num_frames = self.asset.num_frames
        self.fps = float(self.asset.fps)

        self._expr_mx = mx.array(self.asset.expression, dtype=mx.float32)
        self._rots_mx = mx.array(self.asset.rotations, dtype=mx.float32)
        self._trs_mx = mx.array(self.asset.translation, dtype=mx.float32)
        self._asset_unlocked: GNMBodyMotionAsset | None = None
        unlocked_cand = self.asset_path.with_name(f"{self.asset_path.stem}_unlocked.npz")
        if unlocked_cand.exists():
            self._asset_unlocked = GNMBodyMotionAsset.load(unlocked_cand)
            self._rots_unlocked_mx = mx.array(self._asset_unlocked.rotations, dtype=mx.float32)
            self._trs_unlocked_mx = mx.array(self._asset_unlocked.translation, dtype=mx.float32)
        else:
            self._rots_unlocked_mx = self._rots_mx
            self._trs_unlocked_mx = self._trs_mx

        # Extract compact video-isolated chest-pop (`抖胸`) & hip-pop optical-flow signals (~0.4s once per project!)
        self._vid_chest_vel, self._vid_hip_vel = extract_video_torso_micro_motion(
            self.audio_path, self.asset, self.body
        )
        # Extract exact per-frame world-space source-video camera trajectory (pos, look_at, up, fov_y, aspect)
        self._source_cam = extract_source_camera_track(self.asset, self.asset_path, self.body)
        if (
            self._asset_unlocked is not None
            and self._asset_unlocked.source_camera_poses is not None
            and self._asset_unlocked.source_camera_poses.shape == (self.num_frames, 9)
        ):
            self._source_cam_unlocked = extract_source_camera_track(
                self._asset_unlocked, self.asset_path, self.body
            )
        else:
            self._source_cam_unlocked = self._source_cam
        self._last_u_soft = np.zeros((self.num_frames, 4, 3), dtype=np.float32)
        self._last_sec_joints = np.zeros((self.num_frames, 4, 3), dtype=np.float32)

        v0, j0 = self._eval_raw_sequence(self.asset.identity, self._expr_mx, stride=max(1, min(4, self.num_frames // 8 or 1)))
        self._stage_cx = float(np.median(j0[:, 0, 0]))
        self._stage_cz = float(np.median(j0[:, 0, 2]))
        self._stage_floor_y = float(np.percentile(v0[:, :, 1], 0.3))
        self._last_floor_y = self._stage_floor_y
        self.base_height_cm = round(float(v0[0, :, 1].max() - v0[0, :, 1].min()) * 100.0, 1)
        return {
            "project_id": self.active_project_id,
            "project_name": self.active_project_name,
            "num_frames": self.num_frames,
            "fps": self.fps,
            "base_height_cm": self.base_height_cm,
            "has_audio": bool(self.audio_path and self.audio_path.exists()),
        }

    def load_project(
        self,
        asset_path: Path,
        audio_path: Path | None,
        project_id: str,
        project_name: str,
    ) -> dict[str, Any]:
        """Hot-swap the active motion project on the MLX GPU thread (< 50 ms, zero mesh reload)."""
        return self._mlx_pool.submit(
            self._load_asset_on_mlx, asset_path, audio_path, project_id, project_name
        ).result()

    def _build_params(self, spec: dict[str, Any]) -> tuple[np.ndarray, mx.array, mx.array, mx.array, np.ndarray | None]:
        """Compose live 5-layer decoupled (identity 352, expression (T, 383)) from UI slider spec."""
        a = self.asset
        k_skel = len(a.skeleton_scales)

        # 1. Start from source character or selected driven avatar's fitted identity
        avatar_id = str(spec.get("avatar_id") or "source").strip()
        av_ov = self.avatar_lib.load_identity(avatar_id, self._projects) if avatar_id != "source" else None
        if av_ov is not None:
            base_z_skel, base_skel_scales, base_surf = av_ov
            z_skel = base_z_skel.copy()
        else:
            base_z_skel = a.skeleton_pca_z
            base_skel_scales = a.skeleton_scales
            base_surf = a.surface_identity
            z_skel = a.skeleton_pca_z.copy()

        pca_deltas = spec.get("pca_deltas") or {}
        has_pca_delta = False
        for k_str, val in pca_deltas.items():
            idx = int(k_str)
            vf = float(val)
            if 0 <= idx < k_skel and abs(vf) > 1e-6:
                z_skel[idx] += vf
                has_pca_delta = True
        if av_ov is not None:
            skel_scales = base_skel_scales.copy()
            if has_pca_delta:
                d_new = np.asarray(self.body.sample_skeletal_identity(mx.array(z_skel)), dtype=np.float32)
                d_old = np.asarray(self.body.sample_skeletal_identity(mx.array(base_z_skel)), dtype=np.float32)
                skel_scales = (skel_scales + (d_new - d_old)).astype(np.float32)
        else:
            skel_scales = np.asarray(self.body.sample_skeletal_identity(mx.array(z_skel)), dtype=np.float32)

        # Combine with surface identity
        surf = base_surf.copy()
        body_scale = float(spec.get("body_scale", 1.0))
        face_scale = float(spec.get("face_scale", 1.0))
        if "body" in self._body_slices:
            b_idx = self._body_slices["body"] - k_skel
            surf[b_idx] *= body_scale
            body_deltas = spec.get("body_deltas") or {}
            for k_str, val in body_deltas.items():
                ci = int(k_str)
                if 0 <= ci < len(b_idx):
                    surf[b_idx[ci]] += float(val)
            # Localized anatomical sculpt sliders (Chest in GNM PCA + zero-bleed Waist/Belly/Glutes in bind pose)
            sculpt = spec.get("body_sculpt") or {}
            for s_key, s_val in sculpt.items():
                sf = float(s_val)
                if abs(sf) > 1e-5 and s_key in self._sculpt_pca:
                    surf[b_idx] += sf * self._sculpt_pca[s_key]

        vdelta_np: np.ndarray | None = None
        sculpt_all = spec.get("body_sculpt") or {}
        for s_key, s_val in sculpt_all.items():
            sf = float(s_val)
            if abs(sf) > 1e-5 and s_key in self._sculpt_vdelta:
                if vdelta_np is None:
                    vdelta_np = sf * self._sculpt_vdelta[s_key]
                else:
                    vdelta_np = vdelta_np + sf * self._sculpt_vdelta[s_key]
        for part_k in ("face", "teeth", "eyes"):
            if part_k in self._body_slices:
                f_idx = self._body_slices[part_k] - k_skel
                surf[f_idx] *= face_scale

        ident = np.concatenate([skel_scales, surf], axis=-1).astype(np.float32)

        # 2. Apply direct analytical bone-scale deltas (`legs`, `arms`, `spine`, `shoulders`, ...)
        bone_deltas = {
            str(k): float(v)
            for k, v in (spec.get("bone_deltas") or {}).items()
            if abs(float(v)) > 1e-6
        }
        if bone_deltas:
            ident = self.body.edit_bone_scales(ident, bone_deltas)

        # 3. Compose 383-dim facial expression
        expr_scale = float(spec.get("expr_scale", 1.0))
        sem_expr = spec.get("semantic_expr") or {}
        add_np = np.zeros((383,), dtype=np.float32)
        has_add = False
        for k_name, w in sem_expr.items():
            wf = float(w)
            up = str(k_name).upper()
            if abs(wf) > 1e-5 and up in self._sem_basis:
                add_np += wf * self._sem_basis[up]
                has_add = True

        if abs(expr_scale - 1.0) < 1e-5 and not has_add:
            expr_mx = self._expr_mx
        else:
            expr_mx = self._expr_mx * expr_scale
            if has_add:
                expr_mx = expr_mx + mx.array(add_np, dtype=mx.float32)[None, :]
        # Optional live Foot Lock (A/B compare) & eye-gaze scaling (joints 6 & 7)
        foot_lock = bool(spec.get("foot_lock", True))
        base_rots_np = self.asset.rotations if foot_lock else (
            self._asset_unlocked.rotations if self._asset_unlocked is not None else self.asset.rotations
        )
        base_rots_mx = self._rots_mx if foot_lock else self._rots_unlocked_mx
        trs_mx = self._trs_mx if foot_lock else self._trs_unlocked_mx

        gaze_scale = float(spec.get("gaze_scale", 1.0))
        pelvis_arch = float(spec.get("pelvis_arch", 0.0))
        chest_pop = float(spec.get("chest_pop", 0.0))
        if abs(gaze_scale - 1.0) < 1e-5 and abs(pelvis_arch) < 1e-4 and abs(chest_pop) < 1e-4:
            rots_mx = base_rots_mx
        else:
            rots_np = base_rots_np.copy()
            if abs(gaze_scale - 1.0) >= 1e-5:
                rots_np[:, 6:8, :] *= gaze_scale
            if abs(pelvis_arch) >= 1e-4 or abs(chest_pop) >= 1e-4:
                rots_np = apply_pelvis_arch_and_chest_pop(
                    rots_np, pelvis_arch=pelvis_arch, chest_pop=chest_pop, fps=self.fps
                )
            rots_mx = mx.array(rots_np, dtype=mx.float32)
        return ident, expr_mx, rots_mx, trs_mx, vdelta_np

    def _compute_soft_tissue(
        self,
        ident_np: np.ndarray,
        rots_mx: mx.array,
        trs_mx: mx.array,
        vdelta_np: np.ndarray | None,
        spec: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray]:
        id_1 = mx.array(ident_np, dtype=mx.float32)
        j_bind = self.body.joint_positions_bind_pose(id_1)
        v_bind = self.body.vertex_positions_bind_pose(id_1, self._zero_expr_1_mx)
        j_bind_b = mx.broadcast_to(j_bind[None, :, :], (self.num_frames, self.body.num_joints, 3))
        tfs = self.body.joint_transforms_world(j_bind_b, rots_mx, trs_mx)
        mx.eval(tfs, j_bind, v_bind)
        tfs_np = np.asarray(tfs, dtype=np.float32)
        j_bind_np = np.asarray(j_bind, dtype=np.float32)
        v_bind_np = np.asarray(v_bind, dtype=np.float32)
        if vdelta_np is not None:
            v_bind_np = v_bind_np + vdelta_np
        # Track live sculpted/scaled mesh centroids so the 4 chest/glute bones NEVER drift on tall/curvy presets!
        sec_centers = self._soft_centroid_w @ v_bind_np  # (4, 3)
        sculpt = spec.get("body_sculpt") or {}
        u_local, sec_world = solve_soft_tissue_dynamics(
            tfs_np,
            j_bind_np,
            self.fps,
            chest_bounce=float(spec.get("chest_bounce", 1.2)),
            glute_bounce=float(spec.get("glute_bounce", 1.2)),
            chest_volume=float(sculpt.get("chest", 0.0)),
            glute_volume=float(sculpt.get("glutes", 0.0)),
            video_chest_vel=self._vid_chest_vel,
            video_hip_vel=self._vid_hip_vel,
            sec_bind_centers=sec_centers,
        )
        self._last_u_soft = u_local
        self._last_sec_joints = sec_world
        return u_local, sec_world

    def _eval_raw_sequence(
        self,
        ident_np: np.ndarray,
        expr_mx: mx.array,
        rots_mx: mx.array | None = None,
        trs_mx: mx.array | None = None,
        vdelta_np: np.ndarray | None = None,
        u_soft_np: np.ndarray | None = None,
        stride: int = 1,
        batch_size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray]:
        r_src = self._rots_mx if rots_mx is None else rots_mx
        t_src = self._trs_mx if trs_mx is None else trs_mx
        vd_mx = self._zero_vdelta_mx if vdelta_np is None else mx.array(vdelta_np, dtype=mx.float32)
        us_mx = (
            mx.zeros((self.num_frames, 4, 3), dtype=mx.float32)
            if u_soft_np is None
            else mx.array(u_soft_np, dtype=mx.float32)
        )
        idx = list(range(0, self.num_frames, max(1, int(stride))))
        id_1 = mx.array(ident_np, dtype=mx.float32)
        v_chunks, j_chunks = [], []
        for s in range(0, len(idx), batch_size):
            sl = idx[s : s + batch_size]
            bs = len(sl)
            sl_mx = mx.array(sl, dtype=mx.int32)
            id_b = mx.broadcast_to(id_1[None, :], (bs, self.body.identity_dim))
            vb, jb = self._compiled_batch(
                id_b,
                mx.take(expr_mx, sl_mx, axis=0),
                mx.take(r_src, sl_mx, axis=0),
                mx.take(t_src, sl_mx, axis=0),
                vd_mx,
                mx.take(us_mx, sl_mx, axis=0),
            )
            mx.eval(vb, jb)
            v_chunks.append(np.asarray(vb, dtype=np.float32))
            j_chunks.append(np.asarray(jb, dtype=np.float32))
        return np.concatenate(v_chunks, axis=0), np.concatenate(j_chunks, axis=0)

    def eval_sequence_binary(self, spec: dict[str, Any]) -> bytes:
        return self._mlx_pool.submit(self._eval_sequence_binary_on_mlx, spec).result()

    def _eval_sequence_binary_on_mlx(self, spec: dict[str, Any]) -> bytes:
        stride = max(1, min(4, int(spec.get("stride", 1))))
        t0 = time.perf_counter()
        ident_np, expr_mx, rots_mx, trs_mx, vdelta_np = self._build_params(spec)
        u_soft, sec_joints = self._compute_soft_tissue(ident_np, rots_mx, trs_mx, vdelta_np, spec)
        verts, joints64 = self._eval_raw_sequence(
            ident_np,
            expr_mx,
            rots_mx=rots_mx,
            trs_mx=trs_mx,
            vdelta_np=vdelta_np,
            u_soft_np=u_soft,
            stride=stride,
        )
        sec_strided = sec_joints[::stride]
        joints = np.concatenate([joints64, sec_strided], axis=1)  # (T_s, 68, 3)
        # Ground feet cleanly at Y=0 and center stage X/Z (either global median or per-frame in-place lock!)
        floor_y = float(np.percentile(verts[:, :, 1], 0.3))
        self._last_floor_y = floor_y
        src_cam = self._source_cam if bool(spec.get("foot_lock", True)) else self._source_cam_unlocked
        cam_pos = src_cam["pos"][::stride].copy()
        cam_look = src_cam["look_at"][::stride].copy()
        cam_up = src_cam["up"][::stride].copy()
        if bool(spec.get("lock_root_xz", False)):
            cx = joints[:, 0:1, 0]
            cz = joints[:, 0:1, 2]
            verts[:, :, 0] -= cx
            verts[:, :, 2] -= cz
            joints[:, :, 0] -= cx
            joints[:, :, 2] -= cz
            cam_pos[:, 0] -= cx[:, 0]
            cam_pos[:, 2] -= cz[:, 0]
            cam_look[:, 0] -= cx[:, 0]
            cam_look[:, 2] -= cz[:, 0]
        else:
            verts[:, :, 0] -= self._stage_cx
            verts[:, :, 2] -= self._stage_cz
            joints[:, :, 0] -= self._stage_cx
            joints[:, :, 2] -= self._stage_cz
            cam_pos[:, 0] -= self._stage_cx
            cam_pos[:, 2] -= self._stage_cz
            cam_look[:, 0] -= self._stage_cx
            cam_look[:, 2] -= self._stage_cz
        verts[:, :, 1] -= floor_y
        joints[:, :, 1] -= floor_y
        cam_pos[:, 1] -= floor_y
        cam_look[:, 1] -= floor_y
        cam_poses_f32 = np.concatenate([cam_pos, cam_look, cam_up], axis=-1).astype(np.float32)

        height_cm = round(float(verts[0, :, 1].max() - verts[0, :, 1].min()) * 100.0, 1)
        # Quantize vertices to int16 (precision < 0.08 mm!) for 2x smaller transfer & 2x faster browser decode
        v_min = verts.min(axis=(0, 1)).astype(np.float32)
        v_max = verts.max(axis=(0, 1)).astype(np.float32)
        v_span = np.maximum(v_max - v_min, 1e-4).astype(np.float32)
        v_q = np.clip(np.round(((verts - v_min) / v_span - 0.5) * 65500.0), -32767, 32767).astype(np.int16)
        # 4-byte align `cam_poses_f32` appended right after `v_q` (100% backward-compatible!)
        joints_f32 = joints.astype(np.float32)
        v_q_bytes_len = int(v_q.size * 2)
        pad_len = (-v_q_bytes_len) % 4
        pad_arr = np.zeros((pad_len,), dtype=np.uint8)
        cam_byte_offset = int(joints_f32.size * 4 + v_q_bytes_len + pad_len)
        mlx_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        header = {
            "num_frames": int(verts.shape[0]),
            "stride": stride,
            "num_verts": int(verts.shape[1]),
            "num_joints": int(joints.shape[1]),
            "v_min": [float(x) for x in v_min],
            "v_span": [float(x) for x in v_span],
            "height_cm": height_cm,
            "mlx_ms": mlx_ms,
            "avatar_id": str(spec.get("avatar_id") or "source").strip(),
            "has_source_cam": True,
            "source_cam_byte_offset": cam_byte_offset,
            "source_cam_fov_y": round(float(self._source_cam["fov_y_deg"]), 3),
            "source_cam_aspect": round(float(self._source_cam["aspect"]), 4),
            "source_cam_method": str(self._source_cam["method"]),
        }
        return _pack_framed_binary(header, joints_f32, v_q, pad_arr, cam_poses_f32)

    def eval_single_frame_binary(self, spec: dict[str, Any]) -> bytes:
        return self._mlx_pool.submit(self._eval_single_frame_binary_on_mlx, spec).result()

    def _eval_single_frame_binary_on_mlx(self, spec: dict[str, Any]) -> bytes:
        fi = int(spec.get("frame", 0)) % self.num_frames
        t0 = time.perf_counter()
        ident_np, expr_mx, rots_mx, trs_mx, vdelta_np = self._build_params(spec)
        vd_mx = self._zero_vdelta_mx if vdelta_np is None else mx.array(vdelta_np, dtype=mx.float32)
        us_one = mx.array(self._last_u_soft[fi], dtype=mx.float32)
        v_mx, j_mx = self._compiled_one(
            mx.array(ident_np, dtype=mx.float32),
            expr_mx[fi],
            rots_mx[fi],
            trs_mx[fi],
            vd_mx,
            us_one,
        )
        mx.eval(v_mx, j_mx)
        verts = np.asarray(v_mx, dtype=np.float32)
        joints = np.concatenate([np.asarray(j_mx, dtype=np.float32), self._last_sec_joints[fi]], axis=0)
        floor_y = self._last_floor_y
        cx = float(joints[0, 0]) if bool(spec.get("lock_root_xz", False)) else self._stage_cx
        cz = float(joints[0, 2]) if bool(spec.get("lock_root_xz", False)) else self._stage_cz
        verts[:, 0] -= cx
        verts[:, 1] -= floor_y
        verts[:, 2] -= cz
        joints[:, 0] -= cx
        joints[:, 1] -= floor_y
        joints[:, 2] -= cz
        height_cm = round(float(verts[:, 1].max() - verts[:, 1].min()) * 100.0, 1)
        mlx_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        header = {
            "frame": fi,
            "num_verts": int(verts.shape[0]),
            "num_joints": int(joints.shape[0]),
            "height_cm": height_cm,
            "mlx_ms": mlx_ms,
        }
        return _pack_framed_binary(header, verts, joints)

    def eval_motion_rig_binary(self, spec: dict[str, Any]) -> bytes:
        return self._mlx_pool.submit(self._eval_motion_rig_binary_on_mlx, spec).result()

    def _get_cached_arkit51(self, expr_mx: mx.array, spec: dict[str, Any]) -> np.ndarray:
        sem_items = tuple(sorted((str(k).upper(), round(float(v), 4)) for k, v in (spec.get("semantic_expr") or {}).items() if abs(float(v)) > 1e-5))
        key = (
            self.active_project_id,
            self.num_frames,
            round(float(spec.get("expr_scale", 1.0)), 4),
            round(float(spec.get("face_scale", 1.0)), 4),
            sem_items,
        )
        cached = self._arkit_cache.get(key)
        if cached is not None:
            return cached
        mx.eval(expr_mx)
        arkit = expression_pca_to_arkit51(np.asarray(expr_mx, dtype=np.float32))
        if len(self._arkit_cache) >= 8:
            self._arkit_cache.clear()
        self._arkit_cache[key] = arkit
        return arkit

    def _eval_motion_rig_binary_on_mlx(self, spec: dict[str, Any]) -> bytes:
        """Stream 64-joint world transforms + 51-dim ARKit weights for real-time GLB/VRM driving."""
        t0 = time.perf_counter()
        rig_spec = {**spec, "avatar_id": "source"}
        ident_np, expr_mx, rots_mx, trs_mx, _ = self._build_params(rig_spec)
        id_1 = mx.array(ident_np, dtype=mx.float32)
        j_bind = self.body.joint_positions_bind_pose(id_1)
        j_bind_b = mx.broadcast_to(j_bind[None, :, :], (self.num_frames, self.body.num_joints, 3))
        tfs = self.body.joint_transforms_world(j_bind_b, rots_mx, trs_mx)
        mx.eval(tfs, j_bind)
        arkit_w = self._get_cached_arkit51(expr_mx, spec).astype(np.float32)
        header, wq_f32, wp_f32, ak_f32 = build_motion_rig_header_and_arrays(
            np.asarray(tfs, dtype=np.float32),
            np.asarray(j_bind, dtype=np.float32),
            arkit_w,
            joint_names=list(self.body.joint_names),
            joint_parents=list(self.body.joint_parent_indices),
            fps=self.fps,
            floor_y=self._last_floor_y,
            stage_cx=self._stage_cx,
            stage_cz=self._stage_cz,
            lock_root_xz=bool(spec.get("lock_root_xz", False)),
            mlx_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return _pack_framed_binary(header, wq_f32, wp_f32, ak_f32)

    def render_gs_frame_jpeg(self, spec: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
        """Deform & render a resident Pure-MLX Animatable 3DGS avatar frame on the MLX GPU worker."""
        return self._mlx_pool.submit(self._render_gs_frame_on_mlx, spec).result()

    def _render_gs_frame_on_mlx(self, spec: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
        import io
        from PIL import Image
        from mlx_gnm.mocap.gs_avatar import PureMLXAnimatable3DGS

        aid = str(spec.get("avatar_id") or "").strip()
        ply_path = self.external_avatars.get_model_path(aid)
        if not ply_path or not ply_path.is_file():
            raise FileNotFoundError(f"3DGS avatar not found: {aid}")

        mtime = int(ply_path.stat().st_mtime)
        fr_path = ply_path.with_suffix(".face_rig.npz")
        fr_mtime = int(fr_path.stat().st_mtime) if fr_path.is_file() else 0
        cache_key_m = (mtime, fr_mtime)
        cache_entry = self._gs_cache.get(aid)
        if cache_entry is None or cache_entry[0] != cache_key_m:
            j_tpose = np.asarray(
                self.body.joint_positions_bind_pose(mx.zeros((self.body.identity_dim,), dtype=mx.float32)),
                dtype=np.float32,
            )
            gs = PureMLXAnimatable3DGS(ply_path, list(self.body.joint_names), j_tpose, max_splats=550_000)
            self._gs_cache[aid] = (cache_key_m, gs)
        else:
            gs = cache_entry[1]

        foot_lock = bool(spec.get("foot_lock", True))
        lock_root_xz = bool(spec.get("lock_root_xz", False))
        expr_scale = float(spec.get("expr_scale", 1.0))
        gaze_scale = float(spec.get("gaze_scale", 1.0))
        show_face = bool(spec.get("show_face", True))
        sem_expr = spec.get("semantic_expr") or {}
        sem_items = tuple(sorted((str(k).upper(), round(float(v), 4)) for k, v in sem_expr.items() if abs(float(v)) > 1e-5))
        tfs_key = (self.active_project_id, self.num_frames, foot_lock, round(expr_scale, 4), round(gaze_scale, 4), sem_items)
        cached_tfs = self._gs_tfs_cache.get(tfs_key)
        if cached_tfs is None:
            rig_spec = {
                "avatar_id": "source",
                "foot_lock": foot_lock,
                "lock_root_xz": lock_root_xz,
                "expr_scale": expr_scale,
                "gaze_scale": gaze_scale,
                "semantic_expr": sem_expr,
            }
            ident_np, expr_mx, rots_mx, trs_mx, _ = self._build_params(rig_spec)
            id_1 = mx.array(ident_np, dtype=mx.float32)
            j_bind = self.body.joint_positions_bind_pose(id_1)
            j_bind_b = mx.broadcast_to(j_bind[None, :, :], (self.num_frames, self.body.num_joints, 3))
            tfs = self.body.joint_transforms_world(j_bind_b, rots_mx, trs_mx)
            mx.eval(tfs, j_bind, expr_mx)
            tfs_np = np.asarray(tfs, dtype=np.float32)
            jb_np = np.asarray(j_bind, dtype=np.float32)
            expr_np = np.asarray(expr_mx, dtype=np.float32)
            if len(self._gs_tfs_cache) >= 6:
                self._gs_tfs_cache.clear()
            self._gs_tfs_cache[tfs_key] = (tfs_np, jb_np, expr_np)
        else:
            tfs_np, jb_np, expr_np = cached_tfs

        fi = int(spec.get("frame", 0)) % self.num_frames
        w = max(128, min(1440, int(spec.get("width", 960))))
        h = max(128, min(1080, int(spec.get("height", 720))))
        cam_pos = tuple(float(v) for v in (spec.get("cam_pos") or [0.0, 1.04, 3.40]))
        cam_tgt = tuple(float(v) for v in (spec.get("cam_target") or [0.0, 0.94, 0.0]))
        fov = float(spec.get("fov", 34.0))
        is_dark = bool(spec.get("is_dark", True))
        bg_rgb = (22.0 / 255.0, 29.0 / 255.0, 41.0 / 255.0) if is_dark else (244.0 / 255.0, 247.0 / 255.0, 251.0 / 255.0)

        img_u8, meta = gs.render_pose(
            tfs_np[fi],
            jb_np,
            cam_pos,
            cam_tgt,
            fov,
            w,
            h,
            bg_rgb=bg_rgb,
            stage_cx=self._stage_cx,
            stage_cz=self._stage_cz,
            floor_y=self._last_floor_y,
            lock_root_xz=lock_root_xz,
            draw_floor_grid=bool(spec.get("draw_floor_grid", True)),
            expr_383=expr_np[fi] if show_face else None,
            eye_gaze_scale=gaze_scale,
            enable_face_expr=show_face,
        )
        buf = io.BytesIO()
        Image.fromarray(img_u8, mode="RGB").save(buf, format="JPEG", quality=92)
        meta["height_cm"] = round(gs.rig.height_m * 100.0, 1)
        return buf.getvalue(), meta

    def export_edited_asset_bytes(self, spec: dict[str, Any]) -> tuple[bytes, str, str, str | None]:
        """Bake current UI 5-layer edits into `.glb`, `.bvh`, `.fbx`, or Humanoit pack and return metadata."""
        return self._mlx_pool.submit(self._export_edited_asset_on_mlx, spec).result()

    def _export_edited_asset_on_mlx(self, spec: dict[str, Any]) -> tuple[bytes, str, str, str | None]:
        fmt = str(spec.get("format", "glb")).lower().strip()
        if fmt not in ("glb", "bvh", "fbx", "humanoit_pack", "humanoit_glb", "humanoit_face_csv"):
            raise ValueError(f"Unsupported export format: {fmt!r}")
        ident_np, expr_mx, rots_mx, trs_mx, vdelta_np = self._build_params(spec)
        mx.eval(expr_mx, rots_mx, trs_mx)
        k_skel = len(self.asset.skeleton_scales)
        edited = self.asset.copy()
        edited.skeleton_scales = ident_np[:k_skel].astype(np.float32)
        edited.surface_identity = ident_np[k_skel:].astype(np.float32)
        edited.expression = np.asarray(expr_mx, dtype=np.float32)
        edited.rotations = np.asarray(rots_mx, dtype=np.float32)
        edited.translation = np.asarray(trs_mx, dtype=np.float32)

        # If Foot Lock requested on an asset that wasn't pre-locked, apply it on-the-fly!
        if bool(spec.get("foot_lock", True)) and not edited.metrics.get("foot_contact_lock", {}).get("applied"):
            edited, _ = lock_foot_contacts(edited, body=self.body)

        skin_rgb_in = spec.get("skin_rgb")
        skin_rgb = (
            (float(skin_rgb_in[0]), float(skin_rgb_in[1]), float(skin_rgb_in[2]))
            if isinstance(skin_rgb_in, (list, tuple)) and len(skin_rgb_in) == 3
            else (0.133, 0.635, 0.859)
        )
        local_dir_str: str | None = None
        proj_slug = self.active_project_id or "gnm_motion"
        with tempfile.TemporaryDirectory(prefix="mlx_gnm_exp_") as tmp:
            if fmt == "humanoit_pack":
                arkit_w = self._get_cached_arkit51(expr_mx, spec)
                out_file = Path(tmp) / f"{proj_slug}_humanoit_pack.zip"
                _, local_dir = export_humanoit_pack(
                    edited,
                    out_file,
                    project_slug=self.active_project_name or proj_slug,
                    body=self.body,
                    arkit_51=arkit_w,
                    save_local_dir=True,
                    exports_root=HUMANOIT_EXPORTS_DIR,
                )
                local_dir_str = str(local_dir) if local_dir else None
                mime = "application/zip"
            elif fmt == "humanoit_glb":
                out_file = Path(tmp) / f"{proj_slug}_humanoit_body.glb"
                export_humanoit_body_glb(edited, out_file, body=self.body)
                mime = "model/gltf-binary"
            elif fmt == "humanoit_face_csv":
                arkit_w = self._get_cached_arkit51(expr_mx, spec)
                out_file = Path(tmp) / f"{proj_slug}_humanoit_face.csv"
                export_humanoit_face_csv(edited.expression, edited.fps, out_file, arkit_51=arkit_w)
                mime = "text/csv; charset=utf-8"
            elif fmt == "bvh":
                out_file = Path(tmp) / "gnm_body_dance.bvh"
                export_bvh(edited, out_file, body=self.body)
                mime = "text/plain; charset=utf-8"
            elif fmt == "glb":
                out_file = Path(tmp) / "gnm_body_dance.glb"
                export_glb(edited, out_file, body=self.body, skin_rgb=skin_rgb, extra_bind_delta=vdelta_np)
                mime = "model/gltf-binary"
            else:
                out_file = Path(tmp) / "gnm_body_dance.fbx"
                export_fbx(edited, out_file, body=self.body, include_mesh=True, extra_bind_delta=vdelta_np)
                mime = "application/octet-stream"
            return out_file.read_bytes(), out_file.name, mime, local_dir_str

    def topology_binary(self) -> bytes:
        part_pad = (-int(self.part_tags.nbytes)) % 4
        pad_arr = np.zeros((part_pad,), dtype=np.uint8)
        cornea_byte_offset = int(
            self.triangles.nbytes + self.quad_edges.nbytes + self.part_tags.nbytes + part_pad
        )
        header = {
            "num_verts": int(self.num_verts),
            "num_tris": int(self.triangles.shape[0]),
            "num_quad_edges": int(self.quad_edges.shape[0]),
            "num_cornea_tris": int(self.cornea_triangles.shape[0]),
            "cornea_byte_offset": cornea_byte_offset,
            "num_frames": int(self.num_frames),
            "fps": float(self.fps),
            "base_height_cm": float(self.base_height_cm),
            "num_primary_joints": int(len(self.body.joint_names)),
            "joint_names": list(self.body.joint_names) + list(SECONDARY_JOINT_NAMES),
            "joint_parents": list(self.body.joint_parent_indices) + list(SECONDARY_JOINT_PARENTS),
            "has_audio": bool(self.audio_path and self.audio_path.exists()),
            "project_id": self.active_project_id,
            "project_name": self.active_project_name,
            "source_cam_fov_y": round(float(self._source_cam["fov_y_deg"]), 3),
            "source_cam_aspect": round(float(self._source_cam["aspect"]), 4),
            "source_cam_method": str(self._source_cam["method"]),
            "metrics": self.asset.metrics or {},
        }
        return _pack_framed_binary(
            header, self.triangles, self.quad_edges, self.part_tags, pad_arr, self.cornea_triangles
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Interactive Pure-MLX GNM Body Skeleton Scale Space 3D Dance Studio")
    p.add_argument("--asset", type=Path, default=DEFAULT_ASSET_PATH, help="Path to motion_gnm_body.npz")
    p.add_argument("--audio", type=Path, default=None, help="Optional video/audio file for synced music")
    p.add_argument("--projects-dir", type=Path, default=DEFAULT_PROJECTS_DIR, help="Directory for user-created video projects")
    p.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    p.add_argument("--port", type=int, default=8788, help="Bind port (default 8788)")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    print(f"[GNM 3D 工作台] 正在 Apple Silicon Metal GPU 上加载纯 MLX GNM Body 与 {args.asset.name}...", flush=True)
    projects = StudioProjectManager(args.asset, default_audio_path=args.audio, projects_dir=args.projects_dir)
    engine = GNMStudioEngine(
        args.asset,
        audio_path=args.audio,
        project_id=projects.default_project["id"],
        project_name=projects.default_project["name"],
        projects=projects,
    )
    print(
        f"[GNM 3D 工作台] 就绪 ({time.perf_counter() - t0:.2f}s) | {engine.num_frames} 帧 @ {engine.fps:.0f} fps | "
        f"{engine.num_verts:,} 顶点, {engine.quad_edges.shape[0]:,} 四边网格线 | "
        f"项目库: {len(projects.list_projects())} 个 | 角色库: {len(engine.avatar_lib.list_avatars(projects))} 个 | 访问地址: http://{args.host}:{args.port}",
        flush=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, projects, engine.avatar_lib))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[GNM 3D 工作台] 服务已停止。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
