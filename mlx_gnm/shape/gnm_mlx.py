# Copyright 2026 mlx-gnm contributors
# Portions adapted from google/GNM (Copyright 2026 Google LLC), Apache-2.0.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pure-MLX implementation of the GNM parametric shape model.

Loads directly from ``gnm_head.npz`` (or compatible GNM ``.npz`` files) using
only ``mlx.core`` and ``numpy`` — zero dependency on JAX, TensorFlow, or PyTorch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import enum
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

_EPSILON = 1e-8
_SMALL_HALF_ANGLE_SQUARED = 1e-5
_NONZERO_THRESHOLD = 1e-4

NO_TWIST_DRIVER = -1
_RIG_KEY_PREFIX = "deformation_rig/"
_RIG_FLAT_KEYS = (
    f"{_RIG_KEY_PREFIX}joint_names",
    f"{_RIG_KEY_PREFIX}skinning_weights",
    f"{_RIG_KEY_PREFIX}control_joint_indices",
    f"{_RIG_KEY_PREFIX}twist_driver_indices",
    f"{_RIG_KEY_PREFIX}twist_fractions",
)
_DEFAULT_HEAD_NPZ = Path("~/.cache/gnm/models/v4_0/gnm_head.npz")
_DEFAULT_BODY_NPZ = Path("~/.cache/gnm/models/v4_0/gnm_body.npz")
_DEFAULT_LANDMARKS_DIR = (
    Path(__file__).resolve().parents[2]
    / "third_party"
    / "gnm"
    / "gnm"
    / "shape"
    / "data"
    / "landmarks"
)


class JointRotationFrame(enum.StrEnum):
    """Coordinate frame in which GNM joint rotations are expressed."""

    WORLD_ALIGNED = "world_aligned"
    BONE_ALIGNED = "bone_aligned"


class GNMLandmarksType(enum.StrEnum):
    """Available GNM landmark definition files."""

    HEAD_SPARSE_68 = "head_sparse_68"


@dataclasses.dataclass(frozen=True)
class LandmarksConfiguration:
    """Landmark triangle vertex indices and barycentric weights."""

    indices: np.ndarray  # (L, K) int32
    weights: np.ndarray  # (L, K) float32


def load_landmarks(
    landmarks_type: GNMLandmarksType | str = GNMLandmarksType.HEAD_SPARSE_68,
    *,
    landmarks_dir: str | Path | None = None,
) -> LandmarksConfiguration:
    """Loads landmark indices and barycentric weights from a GNM ``.txt`` file."""
    base_dir = Path(landmarks_dir) if landmarks_dir is not None else _DEFAULT_LANDMARKS_DIR
    name = str(landmarks_type)
    path = base_dir / f"{name}.txt"
    data = np.loadtxt(path)
    indices = data[:, ::2].astype(np.int32)
    weights = data[:, 1::2].astype(np.float32)
    return LandmarksConfiguration(indices=indices, weights=weights)


def _cross(a: mx.array, b: mx.array) -> mx.array:
    """3D cross product along the last axis."""
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
    return mx.stack(
        [
            ay * bz - az * by,
            az * bx - ax * bz,
            ax * by - ay * bx,
        ],
        axis=-1,
    )


def _as_mx_float(value: Any, dtype: mx.Dtype = mx.float32) -> mx.array:
    if isinstance(value, mx.array):
        return value.astype(dtype) if value.dtype != dtype else value
    return mx.array(np.asarray(value, dtype=np.float32), dtype=dtype)


def _as_mx_int(value: Any, dtype: mx.Dtype = mx.int32) -> mx.array:
    if isinstance(value, mx.array):
        return value.astype(dtype) if value.dtype != dtype else value
    return mx.array(np.asarray(value, dtype=np.int32), dtype=dtype)


def _as_str_tuple(value: Any) -> tuple[str, ...]:
    arr = np.asarray(value)
    return tuple(str(x) for x in arr.tolist())


def _as_scalar_str(value: Any) -> str:
    arr = np.asarray(value)
    if arr.ndim == 0:
        item = arr.item()
        return item.decode("utf-8") if isinstance(item, (bytes, bytearray)) else str(item)
    return str(value)


def axis_angle_to_rotation_matrix(
    axis_angle: mx.array,
    epsilon: float = _EPSILON,
) -> mx.array:
    """Builds 3x3 rotation matrices from axis-angle vectors using Rodrigues' formula.

    Matches ``gnm.shape.gnm_common.axis_angle_to_rotation_matrix``.
    """
    dtype = axis_angle.dtype
    norm_squared = mx.sum(mx.square(axis_angle), axis=-1, keepdims=True)
    eps = mx.array(epsilon, dtype=dtype)
    angle = mx.sqrt(mx.maximum(norm_squared, eps))
    axis = axis_angle / angle

    sin_angle = mx.sin(angle)[..., None]
    cos_angle = mx.cos(angle)[..., None]

    eye_matrix = mx.eye(3, dtype=dtype)
    matrix = mx.broadcast_to(eye_matrix, (*axis_angle.shape[:-1], 3, 3))

    zeros = mx.zeros_like(axis[..., 0])
    skew_01 = -axis[..., 2]
    skew_02 = axis[..., 1]
    skew_10 = axis[..., 2]
    skew_12 = -axis[..., 0]
    skew_20 = -axis[..., 1]
    skew_21 = axis[..., 0]
    row0 = mx.stack([zeros, skew_01, skew_02], axis=-1)
    row1 = mx.stack([skew_10, zeros, skew_12], axis=-1)
    row2 = mx.stack([skew_20, skew_21, zeros], axis=-1)
    skew = mx.stack([row0, row1, row2], axis=-2)

    return matrix + sin_angle * skew + (1.0 - cos_angle) * (skew @ skew)


def rotation_matrix_to_axis_angles(
    rotation_matrix: mx.array,
    epsilon: float = _EPSILON,
) -> mx.array:
    """Converts 3x3 rotation matrices to axis-angle vectors via quaternions.

    Matches ``gnm.shape.gnm_common.rotation_matrix_to_axis_angles``.
    """
    dtype = rotation_matrix.dtype
    eps = mx.array(epsilon, dtype=dtype)

    m00 = rotation_matrix[..., 0, 0]
    m11 = rotation_matrix[..., 1, 1]
    m22 = rotation_matrix[..., 2, 2]

    t1 = m00 + m11 + m22
    s1 = mx.sqrt(mx.maximum(t1 + 1.0, eps)) * 2.0
    w1 = 0.25 * s1
    x1 = (rotation_matrix[..., 2, 1] - rotation_matrix[..., 1, 2]) / s1
    y1 = (rotation_matrix[..., 0, 2] - rotation_matrix[..., 2, 0]) / s1
    z1 = (rotation_matrix[..., 1, 0] - rotation_matrix[..., 0, 1]) / s1

    s2 = mx.sqrt(mx.maximum(1.0 + m00 - m11 - m22, eps)) * 2.0
    w2 = (rotation_matrix[..., 2, 1] - rotation_matrix[..., 1, 2]) / s2
    x2 = 0.25 * s2
    y2 = (rotation_matrix[..., 0, 1] + rotation_matrix[..., 1, 0]) / s2
    z2 = (rotation_matrix[..., 0, 2] + rotation_matrix[..., 2, 0]) / s2

    s3 = mx.sqrt(mx.maximum(1.0 + m11 - m00 - m22, eps)) * 2.0
    w3 = (rotation_matrix[..., 0, 2] - rotation_matrix[..., 2, 0]) / s3
    x3 = (rotation_matrix[..., 0, 1] + rotation_matrix[..., 1, 0]) / s3
    y3 = 0.25 * s3
    z3 = (rotation_matrix[..., 1, 2] + rotation_matrix[..., 2, 1]) / s3

    s4 = mx.sqrt(mx.maximum(1.0 + m22 - m00 - m11, eps)) * 2.0
    w4 = (rotation_matrix[..., 1, 0] - rotation_matrix[..., 0, 1]) / s4
    x4 = (rotation_matrix[..., 0, 2] + rotation_matrix[..., 2, 0]) / s4
    y4 = (rotation_matrix[..., 1, 2] + rotation_matrix[..., 2, 1]) / s4
    z4 = 0.25 * s4

    cond1 = t1 > 0
    cond2 = (m00 > m11) & (m00 > m22)
    cond3 = m11 > m22

    w = mx.where(cond1, w1, mx.where(cond2, w2, mx.where(cond3, w3, w4)))
    x = mx.where(cond1, x1, mx.where(cond2, x2, mx.where(cond3, x3, x4)))
    y = mx.where(cond1, y1, mx.where(cond2, y2, mx.where(cond3, y3, y4)))
    z = mx.where(cond1, z1, mx.where(cond2, z2, mx.where(cond3, z3, z4)))

    q_xyz = mx.stack([x, y, z], axis=-1)
    w = w[..., None]

    should_flip = w < 0.0
    w = mx.where(should_flip, -w, w)
    q_xyz = mx.where(should_flip, -q_xyz, q_xyz)

    zero = mx.array(0.0, dtype=dtype)
    d = mx.sqrt(mx.maximum(mx.sum(mx.square(q_xyz), axis=-1, keepdims=True), zero))
    alpha = mx.arctan2(d, w)

    safe_d = mx.where(d > 0.0, d, 1.0)
    scale = mx.where(d > 0.0, alpha / safe_d, 1.0)
    return 2.0 * scale * q_xyz


def joint_transforms_world_from_rotation_matrices(
    joints: mx.array,
    rotation_matrices: mx.array,
    translation: mx.array,
    joint_parent_indices: Sequence[int],
) -> mx.array:
    """Computes world-space 4x4 joint transforms via forward kinematics."""
    num_joints = len(joint_parent_indices)
    batch_shape = joints.shape[:-2]

    parent_indices_except_root = mx.array(
        np.asarray(joint_parent_indices[1:], dtype=np.int32), dtype=mx.int32
    )
    joint_parents = mx.take(joints, parent_indices_except_root, axis=-2)

    root_translation = joints[..., 0, :] + translation
    non_root_translations = joints[..., 1:, :] - joint_parents
    local_translations = mx.concatenate(
        [root_translation[..., None, :], non_root_translations], axis=-2
    )

    local_3x4 = mx.concatenate(
        [rotation_matrices, local_translations[..., None]], axis=-1
    )
    bottom_row = mx.broadcast_to(
        mx.array([0.0, 0.0, 0.0, 1.0], dtype=joints.dtype),
        (*batch_shape, num_joints, 1, 4),
    )
    local_transforms = mx.concatenate([local_3x4, bottom_row], axis=-2)

    world_transforms_list = [local_transforms[..., 0, :, :]]
    for joint_idx in range(1, num_joints):
        parent_tf = world_transforms_list[int(joint_parent_indices[joint_idx])]
        current_tf = parent_tf @ local_transforms[..., joint_idx, :, :]
        world_transforms_list.append(current_tf)

    return mx.stack(world_transforms_list, axis=-3)


def joint_transforms_world(
    joints: mx.array,
    rotations: mx.array,
    translation: mx.array,
    joint_parent_indices: Sequence[int],
) -> mx.array:
    """Computes world-space 4x4 joint transforms from axis-angle rotations."""
    rotation_matrices = axis_angle_to_rotation_matrix(rotations)
    return joint_transforms_world_from_rotation_matrices(
        joints=joints,
        rotation_matrices=rotation_matrices,
        translation=translation,
        joint_parent_indices=joint_parent_indices,
    )


def apply_linear_blend_skinning_with_transforms(
    local_vertices: mx.array,
    joint_positions: mx.array,
    joint_transforms_world_local: mx.array,
    skinning_weights: mx.array,
) -> mx.array:
    """Applies Linear Blend Skinning using precomputed world 4x4 joint transforms."""
    r_world = joint_transforms_world_local[..., :3, :3]  # (..., J, 3, 3)
    t_world = joint_transforms_world_local[..., :3, 3]  # (..., J, 3)

    deltas = (r_world @ joint_positions[..., :, None])[..., 0]
    t_bind_to_world = t_world - deltas  # (..., J, 3)

    num_joints = skinning_weights.shape[0]
    num_vertices = skinning_weights.shape[1]
    batch_shape = r_world.shape[:-3]

    # Weight matrix multiply is identical to einsum('jv,...jmn->...vmn') and runs as a single GEMM.
    w_t = mx.transpose(skinning_weights, (1, 0))  # (V, J)
    r_flat = r_world.reshape(*batch_shape, num_joints, 9)
    per_vertex_r = mx.matmul(w_t, r_flat).reshape(*batch_shape, num_vertices, 3, 3)
    per_vertex_t = mx.matmul(w_t, t_bind_to_world)  # (..., V, 3)

    return (per_vertex_r @ local_vertices[..., :, None])[..., 0] + per_vertex_t


def linear_blend_skinning(
    local_vertices: mx.array,
    joint_positions: mx.array,
    rotations: mx.array,
    translation: mx.array,
    skinning_weights: mx.array,
    joint_parent_indices: Sequence[int],
) -> mx.array:
    """Poses vertices using Linear Blend Skinning (LBS)."""
    transforms = joint_transforms_world(
        joints=joint_positions,
        rotations=rotations,
        translation=translation,
        joint_parent_indices=joint_parent_indices,
    )
    return apply_linear_blend_skinning_with_transforms(
        local_vertices=local_vertices,
        joint_positions=joint_positions,
        joint_transforms_world_local=transforms,
        skinning_weights=skinning_weights,
    )


def twist_angles(rotations: mx.array, axes: mx.array) -> mx.array:
    """Returns swing-twist angles of axis-angle rotations about given unit axes.

    Matches ``gnm.shape.gnm_deformation_rig.twist_angles``.
    """
    dtype = rotations.dtype
    half_angle_squared = 0.25 * mx.sum(mx.square(rotations), axis=-1)
    is_small = half_angle_squared <= _SMALL_HALF_ANGLE_SQUARED
    safe_h2 = mx.where(is_small, mx.array(1.0, dtype=dtype), half_angle_squared)
    half_angles = mx.sqrt(safe_h2)

    real_small = 1.0 - half_angle_squared * (0.5 - half_angle_squared / 24.0)
    real = mx.where(is_small, real_small, mx.cos(half_angles))

    imag_scale_small = 0.5 * (
        1.0 - half_angle_squared * (1.0 / 6.0 - half_angle_squared / 120.0)
    )
    imag_scale = mx.where(
        is_small,
        imag_scale_small,
        0.5 * mx.sin(half_angles) / half_angles,
    )

    along_axis = imag_scale * mx.sum(rotations * axes, axis=-1)
    return 2.0 * mx.arctan2(along_axis, real)


@dataclasses.dataclass(frozen=True)
class DeformationRigMLX:
    """Optional deformation rig describing D skinning joints over J control joints."""

    joint_names: tuple[str, ...]
    skinning_weights: mx.array  # (D, V) float32
    control_joint_indices: np.ndarray  # (D,) int32
    twist_driver_indices: np.ndarray  # (D,) int32
    twist_fractions: np.ndarray  # (D,) float32

    @property
    def num_deformation_joints(self) -> int:
        return len(self.joint_names)

    @property
    def num_control_joints(self) -> int:
        mismatches = np.flatnonzero(
            self.control_joint_indices
            != np.arange(self.control_joint_indices.shape[0], dtype=np.int32)
        )
        if mismatches.size == 0:
            return int(self.control_joint_indices.shape[0])
        return int(mismatches[0])

    @property
    def has_helper_joints(self) -> bool:
        return self.num_deformation_joints > self.num_control_joints

    def collapsed_skinning_weights(self) -> mx.array:
        """Collapses helper-joint skinning weights back to (J, V)."""
        if not self.has_helper_joints:
            return self.skinning_weights
        j_count = self.num_control_joints
        num_vertices = self.skinning_weights.shape[1]
        collapsed = mx.zeros((j_count, num_vertices), dtype=self.skinning_weights.dtype)
        ctrl_idx = mx.array(self.control_joint_indices, dtype=mx.int32)
        return collapsed.at[ctrl_idx].add(self.skinning_weights)

    @classmethod
    def from_flat_dict(cls, flat: Mapping[str, Any]) -> DeformationRigMLX:
        missing = [k for k in _RIG_FLAT_KEYS if k not in flat]
        if missing:
            raise KeyError(f"Missing deformation rig keys: {', '.join(missing)}.")
        return cls(
            joint_names=_as_str_tuple(flat[f"{_RIG_KEY_PREFIX}joint_names"]),
            skinning_weights=_as_mx_float(flat[f"{_RIG_KEY_PREFIX}skinning_weights"]),
            control_joint_indices=np.asarray(
                flat[f"{_RIG_KEY_PREFIX}control_joint_indices"], dtype=np.int32
            ).copy(),
            twist_driver_indices=np.asarray(
                flat[f"{_RIG_KEY_PREFIX}twist_driver_indices"], dtype=np.int32
            ).copy(),
            twist_fractions=np.asarray(
                flat[f"{_RIG_KEY_PREFIX}twist_fractions"], dtype=np.float32
            ).copy(),
        )


def deformation_joint_transforms_world(
    joint_transforms: mx.array,
    rotations: mx.array,
    bone_aligned_template_joint_orientations: mx.array | None,
    deformation_rig: DeformationRigMLX,
) -> mx.array:
    """Computes world-space 4x4 transforms of the D deformation joints."""
    ctrl_idx = deformation_rig.control_joint_indices
    driver_idx = deformation_rig.twist_driver_indices
    has_driver = driver_idx != NO_TWIST_DRIVER
    has_any_driver = bool(np.any(has_driver))

    if not has_any_driver and not deformation_rig.has_helper_joints:
        return joint_transforms

    if not has_any_driver:
        return mx.take(
            joint_transforms, mx.array(ctrl_idx, dtype=mx.int32), axis=-3
        )

    if bone_aligned_template_joint_orientations is None:
        raise ValueError(
            "bone_aligned_template_joint_orientations is required when "
            "deformation_rig has twist drivers."
        )

    dtype = joint_transforms.dtype
    followed_np = ctrl_idx[has_driver]
    drivers_np = driver_idx[has_driver]
    is_self_driven = drivers_np == followed_np
    twist_scales = mx.array(
        (deformation_rig.twist_fractions[has_driver] - is_self_driven).astype(
            np.float32
        ),
        dtype=dtype,
    )

    followed_mx = mx.array(followed_np, dtype=mx.int32)
    drivers_mx = mx.array(drivers_np, dtype=mx.int32)

    bone_axes = bone_aligned_template_joint_orientations[:, :, 2].astype(dtype)
    axes = mx.take(bone_axes, followed_mx, axis=0)
    driver_rotations = mx.take(rotations, drivers_mx, axis=-2)
    driver_twists = twist_angles(driver_rotations, axes)
    twists = twist_scales * driver_twists
    twist_matrices = axis_angle_to_rotation_matrix(axes * twists[..., None])

    followed_tf = mx.take(joint_transforms, followed_mx, axis=-3)
    twisted_rot = followed_tf[..., :3, :3] @ twist_matrices
    top_rows = mx.concatenate([twisted_rot, followed_tf[..., :3, 3:4]], axis=-1)
    twisted_tf = mx.concatenate([top_rows, followed_tf[..., 3:4, :]], axis=-2)

    num_ctrl = deformation_rig.num_control_joints
    output_indices = np.where(
        has_driver,
        num_ctrl + np.cumsum(has_driver, dtype=np.int32) - 1,
        ctrl_idx,
    )
    combined = mx.concatenate([joint_transforms, twisted_tf], axis=-3)
    return mx.take(combined, mx.array(output_indices, dtype=mx.int32), axis=-3)


def _check_batch_dims(
    identity: mx.array | None = None,
    expression: mx.array | None = None,
    rotations: mx.array | None = None,
    translation: mx.array | None = None,
) -> tuple[int, ...]:
    shapes: dict[str, tuple[int, ...]] = {}
    if identity is not None:
        shapes["identity"] = identity.shape[:-1]
    if expression is not None:
        shapes["expression"] = expression.shape[:-1]
    if rotations is not None:
        shapes["rotations"] = rotations.shape[:-2]
    if translation is not None:
        shapes["translation"] = translation.shape[:-1]
    if not shapes:
        return ()
    first_name, first_shape = next(iter(shapes.items()))
    for name, shape in shapes.items():
        if shape != first_shape:
            raise ValueError(
                f"Mismatched batch dimensions: {first_name} has {first_shape}, "
                f"but {name} has {shape}."
            )
    return first_shape


class GNMShapeMLX:
    """Pure-MLX parametric GNM head/body shape model."""

    def __init__(
        self,
        *,
        version: str,
        variant: str,
        template_vertex_positions: mx.array,
        template_joint_positions: mx.array,
        vertex_identity_basis: mx.array,
        joint_identity_basis: mx.array,
        expression_basis: mx.array,
        identity_names: tuple[str, ...],
        joint_names: tuple[str, ...],
        expression_names: tuple[str, ...],
        joint_parent_indices: tuple[int, ...],
        skinning_weights: mx.array,
        quads: mx.array,
        triangles: mx.array,
        quad_uvs: mx.array | None = None,
        triangle_uvs: mx.array | None = None,
        mesh_component_names: tuple[str, ...] = (),
        mirror_indices: mx.array | None = None,
        joint_regressor: mx.array | None = None,
        pose_correctives_regressor: mx.array | None = None,
        bone_aligned_template_joint_orientations: mx.array | None = None,
        rotation_frame: JointRotationFrame = JointRotationFrame.WORLD_ALIGNED,
        vertex_groups: mx.array | None = None,
        vertex_group_names: tuple[str, ...] = (),
        deformation_rig: DeformationRigMLX | None = None,
        skeletal_pca_mapping: mx.array | None = None,
    ) -> None:
        self.version = version
        self.variant = variant
        self.template_vertex_positions = template_vertex_positions
        self.template_joint_positions = template_joint_positions
        self.vertex_identity_basis = vertex_identity_basis
        self.joint_identity_basis = joint_identity_basis
        self.expression_basis = expression_basis
        self.identity_names = identity_names
        self.joint_names = joint_names
        self.expression_names = expression_names
        self.joint_parent_indices = joint_parent_indices
        self.skinning_weights = skinning_weights
        self.quads = quads
        self.triangles = triangles
        self.quad_uvs = quad_uvs
        self.triangle_uvs = triangle_uvs
        self.mesh_component_names = mesh_component_names
        self.mirror_indices = mirror_indices
        self.joint_regressor = joint_regressor
        self.pose_correctives_regressor = pose_correctives_regressor
        self.bone_aligned_template_joint_orientations = (
            bone_aligned_template_joint_orientations
        )
        self.rotation_frame = rotation_frame
        self.vertex_groups = vertex_groups
        self.vertex_group_names = vertex_group_names
        self.deformation_rig = deformation_rig
        self.skeletal_pca_mapping = skeletal_pca_mapping

        self._vertex_group_names_lookup: dict[str, int] = {
            name: i for i, name in enumerate(self.vertex_group_names)
        }
        self._landmarks_cache: dict[
            GNMLandmarksType, tuple[mx.array, mx.array]
        ] = {}

        # Pre-flattened bases for single-GEMM linear evaluation.
        self._v_id_flat = self.vertex_identity_basis.reshape(self.identity_dim, -1)
        self._j_id_flat = self.joint_identity_basis.reshape(self.identity_dim, -1)
        self._expr_flat = self.expression_basis.reshape(self.expression_dim, -1)

    @classmethod
    def from_npz(
        cls,
        path: str | Path,
        *,
        rotation_frame: JointRotationFrame | str | None = None,
    ) -> GNMShapeMLX:
        """Loads a GNM model directly from an ``.npz`` archive."""
        npz_path = Path(path).expanduser()
        with np.load(npz_path, allow_pickle=True) as data:
            keys = set(data.files)
            raw = {k: data[k] for k in data.files}

        if rotation_frame is not None:
            frame = JointRotationFrame(str(rotation_frame))
        elif "rotation_frame" in keys and raw["rotation_frame"] is not None:
            frame = JointRotationFrame(_as_scalar_str(raw["rotation_frame"]))
        else:
            frame = JointRotationFrame.WORLD_ALIGNED

        rig: DeformationRigMLX | None = None
        if any(k.startswith(_RIG_KEY_PREFIX) for k in keys):
            rig = DeformationRigMLX.from_flat_dict(raw)

        pose_corr_raw = raw.get("pose_correctives_regressor")
        pose_corr = (
            None
            if pose_corr_raw is None
            or (isinstance(pose_corr_raw, np.ndarray) and pose_corr_raw.dtype == object and pose_corr_raw.item() is None)
            else _as_mx_float(pose_corr_raw)
        )

        orient_raw = raw.get("bone_aligned_template_joint_orientations")
        if orient_raw is None or (
            isinstance(orient_raw, np.ndarray)
            and orient_raw.dtype == object
            and orient_raw.item() is None
        ):
            orientations = None
        else:
            orientations = _as_mx_float(orient_raw)

        skinning_weights = (
            rig.collapsed_skinning_weights()
            if rig is not None
            else _as_mx_float(raw["skinning_weights"])
        )

        return cls(
            version=_as_scalar_str(raw["version"]) if "version" in keys else "unknown",
            variant=_as_scalar_str(raw["variant"]) if "variant" in keys else "unknown",
            template_vertex_positions=_as_mx_float(raw["template_vertex_positions"]),
            template_joint_positions=_as_mx_float(raw["template_joint_positions"]),
            vertex_identity_basis=_as_mx_float(raw["vertex_identity_basis"]),
            joint_identity_basis=_as_mx_float(raw["joint_identity_basis"]),
            expression_basis=_as_mx_float(raw["expression_basis"]),
            identity_names=_as_str_tuple(raw["identity_names"])
            if "identity_names" in keys
            else (),
            joint_names=_as_str_tuple(raw["joint_names"]),
            expression_names=_as_str_tuple(raw["expression_names"])
            if "expression_names" in keys
            else (),
            joint_parent_indices=tuple(
                int(x) for x in np.asarray(raw["joint_parent_indices"]).tolist()
            ),
            skinning_weights=skinning_weights,
            quads=_as_mx_int(raw["quads"]),
            triangles=_as_mx_int(raw["triangles"]),
            quad_uvs=_as_mx_float(raw["quad_uvs"]) if "quad_uvs" in keys else None,
            triangle_uvs=_as_mx_float(raw["triangle_uvs"])
            if "triangle_uvs" in keys
            else None,
            mesh_component_names=_as_str_tuple(raw["mesh_component_names"])
            if "mesh_component_names" in keys
            else (),
            mirror_indices=_as_mx_int(raw["mirror_indices"])
            if "mirror_indices" in keys
            else None,
            joint_regressor=_as_mx_float(raw["joint_regressor"])
            if "joint_regressor" in keys
            else None,
            pose_correctives_regressor=pose_corr,
            bone_aligned_template_joint_orientations=orientations,
            rotation_frame=frame,
            vertex_groups=_as_mx_float(raw["vertex_groups"])
            if "vertex_groups" in keys
            else None,
            vertex_group_names=_as_str_tuple(raw["vertex_group_names"])
            if "vertex_group_names" in keys
            else (),
            deformation_rig=rig if (rig is not None and rig.has_helper_joints) else None,
            skeletal_pca_mapping=_as_mx_float(raw["skeletal_pca_mapping"])
            if "skeletal_pca_mapping" in keys
            and raw["skeletal_pca_mapping"] is not None
            and not (
                isinstance(raw["skeletal_pca_mapping"], np.ndarray)
                and raw["skeletal_pca_mapping"].dtype == object
                and raw["skeletal_pca_mapping"].item() is None
            )
            else None,
        )

    @classmethod
    def from_default_head(
        cls,
        npz_path: str | Path | None = None,
        *,
        rotation_frame: JointRotationFrame | str | None = None,
    ) -> GNMShapeMLX:
        """Loads the cached GNM v4.0 HEAD model."""
        path = Path(npz_path) if npz_path is not None else _DEFAULT_HEAD_NPZ
        return cls.from_npz(path, rotation_frame=rotation_frame)

    @classmethod
    def from_default_body(
        cls,
        npz_path: str | Path | None = None,
        *,
        rotation_frame: JointRotationFrame | str | None = None,
    ) -> GNMShapeMLX:
        """Loads the cached GNM v4.0 BODY (preview) model."""
        path = Path(npz_path) if npz_path is not None else _DEFAULT_BODY_NPZ
        return cls.from_npz(path, rotation_frame=rotation_frame)

    @property
    def num_vertices(self) -> int:
        return int(self.template_vertex_positions.shape[0])

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    @property
    def identity_dim(self) -> int:
        return int(self.vertex_identity_basis.shape[0])

    @property
    def expression_dim(self) -> int:
        return int(self.expression_basis.shape[0])

    def _check_parameter_shapes(
        self,
        identity: mx.array | None = None,
        expression: mx.array | None = None,
        rotations: mx.array | None = None,
        translation: mx.array | None = None,
    ) -> None:
        if identity is not None and (
            identity.ndim < 1 or identity.shape[-1] != self.identity_dim
        ):
            raise ValueError(
                f"identity shape mismatch: expected last dim {self.identity_dim}, "
                f"got {identity.shape}"
            )
        if expression is not None and (
            expression.ndim < 1 or expression.shape[-1] != self.expression_dim
        ):
            raise ValueError(
                f"expression shape mismatch: expected last dim {self.expression_dim}, "
                f"got {expression.shape}"
            )
        if rotations is not None and (
            rotations.ndim < 2
            or rotations.shape[-2] != self.num_joints
            or rotations.shape[-1] != 3
        ):
            raise ValueError(
                f"rotations shape mismatch: expected last dims "
                f"{(self.num_joints, 3)}, got {rotations.shape}"
            )
        if translation is not None and (
            translation.ndim < 1 or translation.shape[-1] != 3
        ):
            raise ValueError(
                f"translation shape mismatch: expected last dim 3, "
                f"got {translation.shape}"
            )

    def bone_aligned_to_world_aligned_rotations(self, rotations: mx.array) -> mx.array:
        """Converts bone-aligned axis-angle rotations to world-aligned space: ``B @ r``."""
        orientations = self.bone_aligned_template_joint_orientations
        if orientations is None:
            return rotations
        return (orientations @ rotations[..., None])[..., 0]

    def world_aligned_to_bone_aligned_rotations(self, rotations: mx.array) -> mx.array:
        """Converts world-aligned axis-angle rotations to bone-aligned space: ``B^T @ r``."""
        orientations = self.bone_aligned_template_joint_orientations
        if orientations is None:
            return rotations
        orient_t = mx.transpose(orientations, (0, 2, 1))
        return (orient_t @ rotations[..., None])[..., 0]

    def vertex_positions_bind_pose(
        self,
        identity: mx.array | None = None,
        expression: mx.array | None = None,
    ) -> mx.array:
        """Computes bind-pose vertices with identity and expression blendshapes."""
        out = self.template_vertex_positions
        if identity is not None:
            id_delta = mx.matmul(identity, self._v_id_flat).reshape(
                *identity.shape[:-1], self.num_vertices, 3
            )
            out = out + id_delta
        if expression is not None:
            expr_delta = mx.matmul(expression, self._expr_flat).reshape(
                *expression.shape[:-1], self.num_vertices, 3
            )
            out = out + expr_delta
        return out

    def joint_positions_bind_pose(
        self,
        identity: mx.array | None = None,
    ) -> mx.array:
        """Computes bind-pose joint positions with identity offsets."""
        out = self.template_joint_positions
        if identity is not None:
            j_delta = mx.matmul(identity, self._j_id_flat).reshape(
                *identity.shape[:-1], self.num_joints, 3
            )
            out = out + j_delta
        return out

    def compute_pose_correctives(self, rotations: mx.array | None) -> mx.array:
        """Computes per-vertex pose corrective offsets ``(..., V, 3)``."""
        if self.pose_correctives_regressor is None or rotations is None:
            if rotations is not None:
                batch_shape = rotations.shape[:-2]
                dtype = rotations.dtype
            else:
                batch_shape = ()
                dtype = self.template_vertex_positions.dtype
            return mx.zeros((*batch_shape, self.num_vertices, 3), dtype=dtype)

        if self.rotation_frame is JointRotationFrame.BONE_ALIGNED:
            self._check_parameter_shapes(rotations=rotations)
            rotations = self.bone_aligned_to_world_aligned_rotations(rotations)

        rot_mats = axis_angle_to_rotation_matrix(rotations)
        eye = mx.eye(3, dtype=rot_mats.dtype)
        pose_features = (rot_mats - eye).reshape(
            *rotations.shape[:-2], self.num_joints * 9
        )
        pose_deltas = mx.matmul(pose_features, self.pose_correctives_regressor)
        return pose_deltas.reshape(*rotations.shape[:-2], self.num_vertices, 3)

    def joint_transforms_world(
        self,
        joints: mx.array,
        rotations: mx.array,
        translation: mx.array,
    ) -> mx.array:
        """Computes world-space 4x4 joint transforms (always world-aligned 3x3 blocks)."""
        if self.rotation_frame is JointRotationFrame.BONE_ALIGNED:
            self._check_parameter_shapes(rotations=rotations)
            rotations = self.bone_aligned_to_world_aligned_rotations(rotations)
        return joint_transforms_world(
            joints=joints,
            rotations=rotations,
            translation=translation,
            joint_parent_indices=self.joint_parent_indices,
        )

    def get_posed_joint_transforms(
        self,
        identity: mx.array,
        rotations: mx.array,
        translation: mx.array,
    ) -> mx.array:
        """Computes posed 4x4 joint transforms (bone-aligned when frame is BONE_ALIGNED)."""
        self._check_parameter_shapes(
            identity=identity, rotations=rotations, translation=translation
        )
        _check_batch_dims(
            identity=identity, rotations=rotations, translation=translation
        )
        world_tfs = self.joint_transforms_world(
            joints=self.joint_positions_bind_pose(identity),
            rotations=rotations,
            translation=translation,
        )
        orientations = self.bone_aligned_template_joint_orientations
        if (
            self.rotation_frame is not JointRotationFrame.BONE_ALIGNED
            or orientations is None
        ):
            return world_tfs
        orientations = orientations.astype(world_tfs.dtype)
        bone_rot = world_tfs[..., :3, :3] @ orientations
        top_rows = mx.concatenate([bone_rot, world_tfs[..., :3, 3:4]], axis=-1)
        return mx.concatenate([top_rows, world_tfs[..., 3:4, :]], axis=-2)

    def vertex_positions_world(
        self,
        vertices: mx.array,
        joints: mx.array,
        rotations: mx.array,
        translation: mx.array,
    ) -> mx.array:
        """Applies Linear Blend Skinning, using ``deformation_rig`` when attached."""
        if self.rotation_frame is JointRotationFrame.BONE_ALIGNED:
            self._check_parameter_shapes(rotations=rotations)
            rotations = self.bone_aligned_to_world_aligned_rotations(rotations)

        rig = self.deformation_rig
        if rig is None:
            return linear_blend_skinning(
                local_vertices=vertices,
                joint_positions=joints,
                rotations=rotations,
                translation=translation,
                skinning_weights=self.skinning_weights,
                joint_parent_indices=self.joint_parent_indices,
            )

        if rig.num_control_joints != self.num_joints:
            raise ValueError(
                f"deformation_rig has {rig.num_control_joints} control joints, "
                f"but joint_names has {self.num_joints} entries."
            )
        control_tfs = joint_transforms_world(
            joints=joints,
            rotations=rotations,
            translation=translation,
            joint_parent_indices=self.joint_parent_indices,
        )
        deform_tfs = deformation_joint_transforms_world(
            joint_transforms=control_tfs,
            rotations=rotations,
            bone_aligned_template_joint_orientations=(
                self.bone_aligned_template_joint_orientations
            ),
            deformation_rig=rig,
        )
        if rig.has_helper_joints:
            ctrl_idx = mx.array(rig.control_joint_indices, dtype=mx.int32)
            deform_joints = mx.take(joints, ctrl_idx, axis=-2)
        else:
            deform_joints = joints
        return apply_linear_blend_skinning_with_transforms(
            local_vertices=vertices,
            joint_positions=deform_joints,
            joint_transforms_world_local=deform_tfs,
            skinning_weights=rig.skinning_weights,
        )

    apply_linear_blend_skinning = vertex_positions_world

    def __call__(
        self,
        identity: mx.array | None = None,
        expression: mx.array | None = None,
        rotations: mx.array | None = None,
        translation: mx.array | None = None,
    ) -> mx.array:
        """Evaluates GNM forward pass -> posed vertices ``(..., V, 3)``."""
        dtype = self.template_vertex_positions.dtype
        identity = _as_mx_float(identity, dtype) if identity is not None else None
        expression = _as_mx_float(expression, dtype) if expression is not None else None
        rotations = _as_mx_float(rotations, dtype) if rotations is not None else None
        translation = _as_mx_float(translation, dtype) if translation is not None else None

        self._check_parameter_shapes(identity, expression, rotations, translation)
        batch_shape = _check_batch_dims(identity, expression, rotations, translation)

        if identity is None:
            identity = mx.zeros((*batch_shape, self.identity_dim), dtype=dtype)
        if expression is None:
            expression = mx.zeros((*batch_shape, self.expression_dim), dtype=dtype)
        if rotations is None:
            rotations = mx.zeros((*batch_shape, self.num_joints, 3), dtype=dtype)
        if translation is None:
            translation = mx.zeros((*batch_shape, 3), dtype=dtype)

        vertices = self.vertex_positions_bind_pose(identity, expression)
        joints = self.joint_positions_bind_pose(identity)
        if self.pose_correctives_regressor is not None:
            vertices = vertices + self.compute_pose_correctives(rotations)
        return self.vertex_positions_world(vertices, joints, rotations, translation)

    @staticmethod
    def extract_landmarks(
        vertices: mx.array,
        indices: mx.array,
        weights: mx.array,
    ) -> mx.array:
        """Extracts 3D landmarks via barycentric gather + weighted sum.

        Works for both sparse (e.g. 68) and dense (e.g. 729) landmark configs.
        ``indices`` has shape ``(L, K)`` (or ``(L,)`` for direct vertex indices)
        and ``weights`` has matching shape ``(L, K)``.
        """
        idx = _as_mx_int(indices)
        w = _as_mx_float(weights, dtype=vertices.dtype)
        if idx.ndim == 1:
            return mx.take(vertices, idx, axis=-2)
        gathered = mx.take(vertices, idx, axis=-2)
        return mx.sum(gathered * w[..., None], axis=-2)

    def vertices_and_landmarks(
        self,
        landmarks_type: GNMLandmarksType | str = GNMLandmarksType.HEAD_SPARSE_68,
        identity: mx.array | None = None,
        expression: mx.array | None = None,
        rotations: mx.array | None = None,
        translation: mx.array | None = None,
        *,
        indices: mx.array | np.ndarray | None = None,
        weights: mx.array | np.ndarray | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Evaluates GNM forward pass and extracts 3D landmarks."""
        vertices = self(
            identity=identity,
            expression=expression,
            rotations=rotations,
            translation=translation,
        )
        if indices is not None and weights is not None:
            return vertices, self.extract_landmarks(vertices, indices, weights)
        lm_type = GNMLandmarksType(str(landmarks_type))
        if lm_type not in self._landmarks_cache:
            cfg = load_landmarks(lm_type)
            self._landmarks_cache[lm_type] = (
                mx.array(cfg.indices, dtype=mx.int32),
                mx.array(cfg.weights, dtype=mx.float32),
            )
        idx, w = self._landmarks_cache[lm_type]
        return vertices, self.extract_landmarks(vertices, idx, w)

    def compute_vertex_normals(self, vertices: mx.array) -> mx.array:
        """Computes area-weighted unit vertex normals ``(..., V, 3)``."""
        batch_dims = vertices.shape[:-2]
        num_vertices = vertices.shape[-2]
        v_flat = vertices.reshape(-1, num_vertices, 3)

        face_vertices = mx.take(v_flat, self.triangles, axis=1)  # (B, T, 3, 3)
        v0 = face_vertices[..., 0, :]
        v1 = face_vertices[..., 1, :]
        v2 = face_vertices[..., 2, :]
        face_normals_area = _cross(v1 - v0, v2 - v0)  # (B, T, 3)

        vertex_normals = mx.zeros_like(v_flat)
        vertex_normals = vertex_normals.at[:, self.triangles, :].add(
            face_normals_area[:, :, None, :]
        )
        normal_magnitudes = mx.linalg.norm(vertex_normals, axis=-1, keepdims=True)
        vertex_normals = vertex_normals / mx.maximum(normal_magnitudes, 1e-8)
        return vertex_normals.reshape(*batch_dims, num_vertices, 3)

    def vertex_group(self, name: str) -> np.ndarray:
        """Returns scalar membership values ``(V,)`` for a named vertex group."""
        if self.vertex_groups is None:
            raise KeyError("Model does not contain vertex_groups.")
        try:
            idx = self._vertex_group_names_lookup[name]
        except KeyError as exc:
            raise KeyError(
                f"Vertex group {name} not found in {self.vertex_group_names}."
            ) from exc
        return np.array(self.vertex_groups[idx])

    def vertex_group_mask(
        self, *names: str, threshold: float = _NONZERO_THRESHOLD
    ) -> np.ndarray:
        """Returns boolean mask ``(V,)`` using GNM's `[|&-][~]name` syntax."""
        mask = np.zeros(self.num_vertices, dtype=bool)
        for name in names:
            op, inv = "|", False
            if name[0] in "|&-":
                op, name = name[0], name[1:]
            if name[0] == "~":
                inv, name = True, name[1:]
            group_mask = self.vertex_group(name) > threshold
            if inv:
                group_mask = ~group_mask
            if op == "|":
                mask |= group_mask
            elif op == "&":
                mask &= group_mask
            elif op == "-":
                mask &= ~group_mask
        return mask

    def vertex_group_indices(
        self, *names: str, threshold: float = _NONZERO_THRESHOLD
    ) -> np.ndarray:
        """Returns integer indices of vertices belonging to the given group(s)."""
        return np.where(self.vertex_group_mask(*names, threshold=threshold))[0]

    # --- 61-dim analytical bone-scale & decoupled identity helpers (GNM Body) ---

    def identity_region_slices(self) -> dict[str, np.ndarray]:
        """Groups identity indices by semantic prefix (`skel`, `body`, `face`, `teeth`, `hand`, `eyes`)."""
        groups: dict[str, list[int]] = {}
        for idx, name in enumerate(self.identity_names):
            prefix = name.split("_", 1)[0]
            groups.setdefault(prefix, []).append(idx)
        return {k: np.asarray(v, dtype=np.int32) for k, v in groups.items()}

    def bone_scale_std(self) -> np.ndarray:
        """Returns marginal 1-sigma per-bone axial length scale stds `(K,)`."""
        if self.skeletal_pca_mapping is None:
            raise ValueError("Model does not provide skeletal_pca_mapping.")
        mapping = np.asarray(self.skeletal_pca_mapping, dtype=np.float32)
        return np.linalg.norm(mapping, axis=0).astype(np.float32)

    def sample_skeletal_identity(self, z: mx.array | np.ndarray) -> mx.array:
        """Maps standard normal latents `z (..., K)` -> correlated bone-scale deltas `c = z @ W`."""
        if self.skeletal_pca_mapping is None:
            raise ValueError("Model does not provide skeletal_pca_mapping.")
        z_mx = _as_mx_float(z, dtype=self.skeletal_pca_mapping.dtype)
        return mx.matmul(z_mx, self.skeletal_pca_mapping)

    def edit_bone_scales(
        self,
        identity: np.ndarray | mx.array,
        bone_deltas: Mapping[str, float],
    ) -> np.ndarray:
        """Returns a copy of `identity` with named bone-length deltas applied cleanly.

        Supports both exact skeletal names (`skel_left_leg`, `left_leg`) and friendly group
        aliases (`legs`, `arms`, `spine`, `neck`, `head`, `shoulders`, `hands`, `feet`).
        """
        out = np.asarray(identity, dtype=np.float32).copy()
        # In GNM Body, `skel_<child>` scales the bone segment `parent -> child`:
        #   thigh = skel_*_knee, shin = skel_*_foot, upper_arm = skel_*_elbow, forearm = skel_*_hand
        alias_exact: dict[str, tuple[str, ...]] = {
            "legs": ("skel_left_knee", "skel_right_knee", "skel_left_foot", "skel_right_foot"),
            "arms": ("skel_left_elbow", "skel_right_elbow", "skel_left_hand", "skel_right_hand"),
            "shoulders": ("skel_left_shoulder", "skel_right_shoulder", "skel_left_arm", "skel_right_arm"),
            "spine": ("skel_spine_1", "skel_spine_2", "skel_spine_3"),
            "neck": ("skel_neck",),
            "head": ("skel_head",),
            "feet": ("skel_left_toe_base", "skel_right_toe_base"),
            "hips": ("skel_left_leg", "skel_right_leg"),
        }
        skel_names = [
            (i, n) for i, n in enumerate(self.identity_names) if n.startswith("skel_")
        ]
        for key, delta in bone_deltas.items():
            low = key.lower()
            d_val = float(delta)
            matched = False
            if low in alias_exact:
                wanted = set(alias_exact[low])
                for i, name in skel_names:
                    if name.lower() in wanted:
                        out[..., i] += d_val
                        matched = True
            elif low == "hands":
                for i, name in skel_names:
                    if any(tok in name.lower() for tok in ("thumb", "index", "middle", "ring", "pinky")):
                        out[..., i] += d_val
                        matched = True
            else:
                target = low if low.startswith("skel_") else f"skel_{low}"
                for i, name in skel_names:
                    if name.lower() == target:
                        out[..., i] += d_val
                        matched = True
            if not matched:
                raise KeyError(f"Unknown bone scale key or alias: {key!r}")
        return out
