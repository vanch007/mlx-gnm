"""5-layer decoupled GNM Body motion asset with live post-editing & mesh export.

Layers stored independently in `motion_gnm_body.npz`:
  1. `skeleton_pca_z (61,)` / `skeleton_scales (61,)` — analytical per-bone axial scales
  2. `surface_identity (291,)` — `body (100) | face (100) | teeth (80) | hand (8) | eyes (3)`
  3. `expression (T, 383)` — shared GNM Head micro-expressions
  4. `rotations (T, 64, 3)` — 64 control joints driving the 88-joint swing-twist LBS rig
  5. `translation (T, 3)` — world root translation
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_gnm.mocap.correspondence import gnm_world_to_mhr
from mlx_gnm.shape.gnm_mlx import GNMShapeMLX, JointRotationFrame


@dataclasses.dataclass
class GNMBodyMotionAsset:
    """Editable 5-layer GNM Body motion sequence."""

    skeleton_pca_z: np.ndarray     # (61,)
    skeleton_scales: np.ndarray    # (61,)
    surface_identity: np.ndarray   # (291,)
    expression: np.ndarray         # (T, 383)
    rotations: np.ndarray          # (T, 64, 3)
    translation: np.ndarray        # (T, 3)
    fps: float = 30.0
    rotation_frame: str = "world_aligned"
    camera_meta: dict = dataclasses.field(default_factory=dict)
    camera_frame_shifts: np.ndarray | None = None  # optional (T, 3) Blender camera-space offset
    source_camera_poses: np.ndarray | None = None  # optional (T, 9) world-space [pos(3), look_at(3), up(3)]
    metrics: dict = dataclasses.field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return int(self.rotations.shape[0])

    @property
    def identity(self) -> np.ndarray:
        return np.concatenate([self.skeleton_scales, self.surface_identity], axis=-1).astype(np.float32)

    def copy(self) -> GNMBodyMotionAsset:
        return GNMBodyMotionAsset(
            skeleton_pca_z=self.skeleton_pca_z.copy(),
            skeleton_scales=self.skeleton_scales.copy(),
            surface_identity=self.surface_identity.copy(),
            expression=self.expression.copy(),
            rotations=self.rotations.copy(),
            translation=self.translation.copy(),
            fps=float(self.fps),
            rotation_frame=str(self.rotation_frame),
            camera_meta=dict(self.camera_meta),
            camera_frame_shifts=(
                self.camera_frame_shifts.copy() if self.camera_frame_shifts is not None else None
            ),
            source_camera_poses=(
                self.source_camera_poses.copy() if self.source_camera_poses is not None else None
            ),
            metrics=dict(self.metrics),
        )

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = dict(
            skeleton_pca_z=self.skeleton_pca_z.astype(np.float32),
            skeleton_scales=self.skeleton_scales.astype(np.float32),
            surface_identity=self.surface_identity.astype(np.float32),
            identity=self.identity,
            expression=self.expression.astype(np.float32),
            rotations=self.rotations.astype(np.float32),
            translation=self.translation.astype(np.float32),
            fps=np.float32(self.fps),
            rotation_frame=np.array(self.rotation_frame),
            camera_meta_json=np.array(json.dumps(self.camera_meta)),
            metrics_json=np.array(json.dumps(self.metrics)),
        )
        if self.camera_frame_shifts is not None:
            payload["camera_frame_shifts"] = self.camera_frame_shifts.astype(np.float32)
        if self.source_camera_poses is not None:
            payload["source_camera_poses"] = self.source_camera_poses.astype(np.float32)
        np.savez_compressed(p, **payload)
        return p

    @classmethod
    def load(cls, path: str | Path) -> GNMBodyMotionAsset:
        with np.load(Path(path), allow_pickle=False) as d:
            return cls(
                skeleton_pca_z=d["skeleton_pca_z"].astype(np.float32),
                skeleton_scales=d["skeleton_scales"].astype(np.float32),
                surface_identity=d["surface_identity"].astype(np.float32),
                expression=d["expression"].astype(np.float32),
                rotations=d["rotations"].astype(np.float32),
                translation=d["translation"].astype(np.float32),
                fps=float(d["fps"]) if "fps" in d.files else 30.0,
                rotation_frame=str(d["rotation_frame"].item()) if "rotation_frame" in d.files else "world_aligned",
                camera_meta=json.loads(str(d["camera_meta_json"].item())) if "camera_meta_json" in d.files else {},
                camera_frame_shifts=(
                    d["camera_frame_shifts"].astype(np.float32) if "camera_frame_shifts" in d.files else None
                ),
                source_camera_poses=(
                    d["source_camera_poses"].astype(np.float32) if "source_camera_poses" in d.files else None
                ),
                metrics=json.loads(str(d["metrics_json"].item())) if "metrics_json" in d.files else {},
            )

    # --- Live 5-Layer Decoupled Editing API (zero re-fitting!) ---

    def with_bone_scales(
        self,
        body: GNMShapeMLX,
        bone_deltas: Mapping[str, float],
    ) -> GNMBodyMotionAsset:
        """Edit analytical per-bone axial lengths (e.g. `{'legs': +0.18, 'arms': +0.05}`)."""
        out = self.copy()
        edited_id = body.edit_bone_scales(out.identity, bone_deltas)
        k = len(out.skeleton_scales)
        out.skeleton_scales = edited_id[:k].astype(np.float32)
        return out

    def with_skeleton_pca_delta(
        self,
        body: GNMShapeMLX,
        z_delta: np.ndarray,
    ) -> GNMBodyMotionAsset:
        """Shift correlated human proportions in the 61-dim skeletal PCA space."""
        out = self.copy()
        out.skeleton_pca_z = (out.skeleton_pca_z + np.asarray(z_delta, dtype=np.float32)).astype(np.float32)
        out.skeleton_scales = np.asarray(body.sample_skeletal_identity(out.skeleton_pca_z), dtype=np.float32)
        return out

    def with_surface_edit(
        self,
        body: GNMShapeMLX,
        *,
        body_scale: float = 1.0,
        body_delta: np.ndarray | None = None,
        face_scale: float = 1.0,
        face_delta: np.ndarray | None = None,
        hand_scale: float = 1.0,
    ) -> GNMBodyMotionAsset:
        """Edit decoupled body/face/hand surface modes without touching skeleton or pose."""
        out = self.copy()
        k = len(out.skeleton_scales)
        slices = body.identity_region_slices()
        if "body" in slices:
            idx = slices["body"] - k
            out.surface_identity[idx] *= float(body_scale)
            if body_delta is not None:
                d = np.asarray(body_delta, dtype=np.float32).reshape(-1)
                n = min(len(idx), len(d))
                out.surface_identity[idx[:n]] += d[:n]
        if "face" in slices:
            idx = slices["face"] - k
            out.surface_identity[idx] *= float(face_scale)
            if face_delta is not None:
                d = np.asarray(face_delta, dtype=np.float32).reshape(-1)
                n = min(len(idx), len(d))
                out.surface_identity[idx[:n]] += d[:n]
        if "hand" in slices:
            idx = slices["hand"] - k
            out.surface_identity[idx] *= float(hand_scale)
        return out

    def with_expression_edit(
        self,
        *,
        scale: float = 1.0,
        additive: np.ndarray | None = None,
    ) -> GNMBodyMotionAsset:
        """Amplify or blend 383-dim facial expressions independently of body motion."""
        out = self.copy()
        out.expression = out.expression * float(scale)
        if additive is not None:
            add = np.asarray(additive, dtype=np.float32).reshape(-1)
            n = min(out.expression.shape[-1], len(add))
            out.expression[:, :n] += add[:n]
        return out

    # --- Evaluation & Export ---

    def evaluate_vertices(
        self,
        body: GNMShapeMLX | None = None,
        *,
        batch_size: int = 32,
        to_mhr_opencv: bool = False,
    ) -> np.ndarray:
        """Evaluate all `T` frames of posed 37,105-vertex GNM Body meshes on MLX Metal GPU."""
        if body is None:
            body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame(self.rotation_frame))
        T = self.num_frames
        id_1 = mx.array(self.identity, dtype=mx.float32)
        fwd = mx.compile(lambda i, e, r, t: body(i, e, r, t))
        chunks = []
        for s in range(0, T, batch_size):
            e = min(T, s + batch_size)
            bs = e - s
            id_b = mx.broadcast_to(id_1[None, :], (bs, body.identity_dim))
            v = fwd(
                id_b,
                mx.array(self.expression[s:e]),
                mx.array(self.rotations[s:e]),
                mx.array(self.translation[s:e]),
            )
            mx.eval(v)
            arr = np.asarray(v, dtype=np.float32)
            if to_mhr_opencv:
                arr = gnm_world_to_mhr(arr)
            chunks.append(arr)
        return np.concatenate(chunks, axis=0)

    def export_blender_vertices(
        self,
        out_verts_dir: str | Path,
        body: GNMShapeMLX | None = None,
        *,
        frame_indices: np.ndarray | list[int] | None = None,
        match_camera: bool = True,
        ground_y: float | None = None,
    ) -> tuple[list[Path], np.ndarray]:
        """Write per-frame `.npy` vertices in Blender Y-up / -Z camera space.

        When `match_camera=True` and `self.camera_frame_shifts` is set, adds the exact per-frame
        shift matching the original perspective camera. When `ground_y` is provided, aligns the
        0.5-percentile foot floor to `ground_y` (ideal for full-body bone-scale comparison).
        """
        out_dir = Path(out_verts_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if frame_indices is not None:
            idx = np.asarray(frame_indices, dtype=np.int32)
            sub = GNMBodyMotionAsset(
                skeleton_pca_z=self.skeleton_pca_z,
                skeleton_scales=self.skeleton_scales,
                surface_identity=self.surface_identity,
                expression=self.expression[idx],
                rotations=self.rotations[idx],
                translation=self.translation[idx],
                fps=self.fps,
                rotation_frame=self.rotation_frame,
                camera_meta=self.camera_meta,
                camera_frame_shifts=(
                    self.camera_frame_shifts[idx] if self.camera_frame_shifts is not None else None
                ),
            )
            verts_world = sub.evaluate_vertices(body=body, to_mhr_opencv=False)
            shifts = sub.camera_frame_shifts
        else:
            idx = np.arange(self.num_frames, dtype=np.int32)
            verts_world = self.evaluate_vertices(body=body, to_mhr_opencv=False)
            shifts = self.camera_frame_shifts

        verts_bl = verts_world.copy()
        if match_camera and shifts is not None:
            verts_bl = verts_bl + shifts[:, None, :]
        if ground_y is not None:
            base_min_y = float(np.percentile(verts_bl[:, :, 1], 0.5))
            verts_bl[:, :, 1] += float(ground_y) - base_min_y

        paths: list[Path] = []
        for local_i, orig_i in enumerate(idx):
            p = out_dir / f"v_{int(orig_i):06d}.npy"
            np.save(p, verts_bl[local_i].astype(np.float32))
            paths.append(p)
        return paths, verts_bl
