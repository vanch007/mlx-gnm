# Copyright 2026 Google LLC / mlx-gnm contributors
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

"""Pure-MLX loss terms and geometry helpers for GNM first-order fitting.

Mirrors the canonical single-image fitting terms from
``gnm/prediction/fitter/losses/face_losses.py`` (``build_face_loss``) with zero
JAX/Optax/TensorFlow runtime dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import enum
import math
from pathlib import Path
from typing import Any, Final

import mlx.core as mx
import numpy as np
from scipy import spatial

_DEFAULT_VERTEX_GROUPS_DIR: Final[Path] = (
    Path(__file__).resolve().parents[2]
    / "third_party"
    / "gnm"
    / "gnm"
    / "prediction"
    / "data"
    / "fitter"
    / "vertex_groups"
)

_DEFAULT_TEETH_QUERY_POINT_COUNT: Final[int] = 192
_DEFAULT_TONGUE_QUERY_POINT_COUNT: Final[int] = 400
_F32_EPS: Final[float] = float(np.finfo(np.float32).eps)

# ---------------------------------------------------------------------------
# Safe differentiable math helpers (pure MLX)
# ---------------------------------------------------------------------------


def safe_div(
    numerator: mx.array,
    denominator: mx.array,
    *,
    epsilon: float = _F32_EPS,
) -> mx.array:
    """NaN-safe elementwise division with finite gradients at zero."""
    safe_den = mx.where(
        mx.abs(denominator) < epsilon,
        mx.where(denominator < 0.0, -epsilon, epsilon),
        denominator,
    )
    return numerator / safe_den


def safe_norm(
    x: mx.array,
    axis: int = -1,
    keepdims: bool = False,
    epsilon: float = _F32_EPS,
) -> mx.array:
    """Numerically safe Euclidean norm with finite gradients at zero."""
    sq_sum = mx.sum(x * x, axis=axis, keepdims=keepdims)
    safe_sq = mx.maximum(sq_sum, epsilon * epsilon)
    return mx.where(sq_sum > 0.0, mx.sqrt(safe_sq), 0.0)


def safe_normalize(
    x: mx.array,
    axis: int = -1,
    epsilon: float = _F32_EPS,
) -> mx.array:
    """Normalizes vectors along ``axis`` with zero-safe gradients."""
    norm = safe_norm(x, axis=axis, keepdims=True, epsilon=epsilon)
    safe_div_norm = mx.where(norm > 0.0, norm, 1.0)
    return mx.where(norm > 0.0, x / safe_div_norm, 0.0)


def _cross(a: mx.array, b: mx.array) -> mx.array:
    """Cross product along the last dimension (size 3)."""
    return mx.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        axis=-1,
    )


def safe_angle_between_vectors(
    vector_a: mx.array,
    vector_b: mx.array,
    epsilon: float = _F32_EPS,
) -> tuple[mx.array, mx.array]:
    """Computes angle in [0, pi] and raw dot product between 3D vectors."""
    dot_product = mx.sum(vector_a * vector_b, axis=-1)
    unit_a = safe_normalize(vector_a, axis=-1, epsilon=epsilon)
    unit_b = safe_normalize(vector_b, axis=-1, epsilon=epsilon)
    unit_cross = _cross(unit_a, unit_b)
    unit_cross_norm = safe_norm(unit_cross, axis=-1, epsilon=epsilon)
    unit_dot = mx.sum(unit_a * unit_b, axis=-1)

    sq_norm = unit_cross_norm * unit_cross_norm + unit_dot * unit_dot
    is_zero = sq_norm <= 0.0
    safe_cross = mx.where(is_zero, 0.0, unit_cross_norm)
    safe_dot = mx.where(is_zero, 1.0, unit_dot)
    angle = mx.arctan2(safe_cross, safe_dot)
    return mx.where(is_zero, 0.0, angle), dot_product


def point_to_plane_distance(
    points: mx.array,
    plane_points: mx.array,
    plane_normals: mx.array,
) -> mx.array:
    """Signed point-to-plane distance ``(points - plane_points) . normals``."""
    return mx.sum((points - plane_points) * plane_normals, axis=-1)


def smooth_ramp(
    values: mx.array,
    ramp_start: float,
    ramp_width: float,
) -> mx.array:
    """Cosine ramp from 0 to 1 over ``[ramp_start, ramp_start + ramp_width]``."""
    rel = (values - ramp_start) / ramp_width
    clipped = mx.clip(rel, 0.0, 1.0)
    return 0.5 * (1.0 - mx.cos(math.pi * clipped))


def compute_vertex_normals(
    vertices: mx.array,
    triangles: mx.array,
) -> mx.array:
    """Computes angle-weighted unit vertex normals for a triangle mesh.

    Supports ``vertices`` of shape ``(..., V, 3)`` and ``triangles`` of shape
    ``(T, 3)``. Matches ``gnm.prediction.fitter.math.compute_vertex_normals``.
    """
    t0 = triangles[:, 0]
    t1 = triangles[:, 1]
    t2 = triangles[:, 2]

    v0 = mx.take(vertices, t0, axis=-2)
    v1 = mx.take(vertices, t1, axis=-2)
    v2 = mx.take(vertices, t2, axis=-2)

    edge_01 = v1 - v0
    edge_02 = v2 - v0
    edge_12 = v2 - v1

    unit_face_normals = safe_normalize(_cross(edge_01, edge_02), axis=-1, epsilon=1e-12)
    unit_01 = safe_normalize(edge_01, axis=-1, epsilon=1e-12)
    unit_02 = safe_normalize(edge_02, axis=-1, epsilon=1e-12)
    unit_12 = safe_normalize(edge_12, axis=-1, epsilon=1e-12)

    chord_0 = safe_norm(unit_01 - unit_02, axis=-1, epsilon=1e-12)
    angle_0 = 2.0 * mx.arcsin(mx.clip(0.5 * chord_0, 0.0, 1.0 - 1e-7))

    chord_1 = safe_norm(-unit_01 - unit_12, axis=-1, epsilon=1e-12)
    angle_1 = 2.0 * mx.arcsin(mx.clip(0.5 * chord_1, 0.0, 1.0 - 1e-7))

    chord_2 = safe_norm(-unit_02 + unit_12, axis=-1, epsilon=1e-12)
    angle_2 = 2.0 * mx.arcsin(mx.clip(0.5 * chord_2, 0.0, 1.0 - 1e-7))

    orig_shape = vertices.shape
    v_count = orig_shape[-2]
    v_flat = vertices.reshape(-1, v_count, 3)
    batch_size = v_flat.shape[0]
    vn = mx.zeros_like(v_flat)

    for corner_idx, corner_angle in ((t0, angle_0), (t1, angle_1), (t2, angle_2)):
        w_normal = (corner_angle[..., None] * unit_face_normals).reshape(
            batch_size, -1, 3
        )
        vn = vn.at[:, corner_idx, :].add(w_normal)

    vn = vn.reshape(orig_shape)
    norms = safe_norm(vn, axis=-1, keepdims=True, epsilon=1e-12)
    unit_normals = vn / mx.maximum(norms, 1e-12)
    fallback = mx.broadcast_to(
        mx.array([1.0, 0.0, 0.0], dtype=vertices.dtype), orig_shape
    )
    return mx.where(norms <= 1e-12, fallback, unit_normals)


def axis_angle_to_rotation_matrix(rotvec: mx.array) -> mx.array:
    """Rodrigues formula converting axis-angle ``(..., 3)`` to ``(..., 3, 3)``."""
    theta_sq = mx.sum(rotvec * rotvec, axis=-1, keepdims=True)
    theta = mx.sqrt(mx.maximum(theta_sq, 1e-12))
    small = theta_sq < 1e-8
    axis = rotvec / mx.where(small, 1.0, theta)

    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = mx.zeros_like(x)
    k = mx.stack(
        [
            mx.stack([zero, -z, y], axis=-1),
            mx.stack([z, zero, -x], axis=-1),
            mx.stack([-y, x, zero], axis=-1),
        ],
        axis=-2,
    )
    rx, ry, rz = rotvec[..., 0], rotvec[..., 1], rotvec[..., 2]
    zero_r = mx.zeros_like(rx)
    k_raw = mx.stack(
        [
            mx.stack([zero_r, -rz, ry], axis=-1),
            mx.stack([rz, zero_r, -rx], axis=-1),
            mx.stack([-ry, rx, zero_r], axis=-1),
        ],
        axis=-2,
    )
    eye = mx.broadcast_to(mx.eye(3, dtype=rotvec.dtype), (*rotvec.shape[:-1], 3, 3))
    sin_t = mx.sin(theta)[..., None]
    one_m_cos = (1.0 - mx.cos(theta))[..., None]
    rot_exact = eye + sin_t * k + one_m_cos * (k @ k)
    rot_small = eye + k_raw + 0.5 * (k_raw @ k_raw)
    return mx.where(small[..., None], rot_small, rot_exact)


def project_pinhole(
    points_3d: mx.array,
    focal_length: mx.array,
    principal_point: mx.array,
    position: mx.array | None = None,
    rotation: mx.array | None = None,
    *,
    silence_nans: bool = True,
) -> mx.array:
    """Projects 3D world points ``(..., N, 3)`` into 2D pixel coordinates ``(..., N, 2)``.

    Mirrors ``gnm.prediction.fitter.camera.PinholeCamera.project``.
    """
    pts = points_3d
    if position is not None:
        pts = pts - position[..., None, :]
    if rotation is not None:
        rot_mat = axis_angle_to_rotation_matrix(rotation)
        pts = mx.einsum("...ij,...nj->...ni", rot_mat, pts)

    local_x = pts[..., 0]
    local_y = pts[..., 1]
    local_z = pts[..., 2]
    if silence_nans:
        norm_x = safe_div(local_x, local_z)
        norm_y = safe_div(local_y, local_z)
    else:
        norm_x = local_x / local_z
        norm_y = local_y / local_z

    fx = focal_length[..., 0][..., None]
    fy = focal_length[..., 1][..., None]
    cx = principal_point[..., 0][..., None]
    cy = principal_point[..., 1][..., None]
    return mx.stack([fx * norm_x + cx, fy * norm_y + cy], axis=-1)


# ---------------------------------------------------------------------------
# Robust kernels
# ---------------------------------------------------------------------------


class RobustKernelType(enum.StrEnum):
    L1 = "l1"
    L2 = "l2"


class L1Robustifier:
    """Elementwise L1 (absolute value) robustifier."""

    def __call__(self, residuals: mx.array) -> mx.array:
        return mx.abs(residuals)


class L2Robustifier:
    """Elementwise L2 (squared) robustifier."""

    def __call__(self, residuals: mx.array) -> mx.array:
        return residuals * residuals


Robustifier = L1Robustifier | L2Robustifier


# ---------------------------------------------------------------------------
# Reduction helper
# ---------------------------------------------------------------------------


class Reduction(enum.StrEnum):
    MEAN = "mean"
    SUM = "sum"
    NONE = "none"


def _reduce(
    values: mx.array,
    mask: mx.array | None = None,
    reduction: Reduction = Reduction.MEAN,
    epsilon: float = 1e-8,
) -> mx.array:
    if reduction == Reduction.NONE:
        if mask is None:
            return values
        return values * mask.astype(values.dtype)
    if mask is None:
        if reduction == Reduction.SUM:
            return mx.sum(values)
        return mx.mean(values)
    w = mx.broadcast_to(mask.astype(values.dtype), values.shape)
    weighted_sum = mx.sum(values * w)
    if reduction == Reduction.SUM:
        return weighted_sum
    denom = mx.maximum(mx.sum(w), epsilon)
    return weighted_sum / denom


# ---------------------------------------------------------------------------
# 1. Landmark Reprojection Loss
# ---------------------------------------------------------------------------


def landmark_reprojection_loss(
    predicted_2d: mx.array,
    target_2d: mx.array,
    weights: mx.array | None = None,
    *,
    robustifier: Robustifier | None = None,
    mask: mx.array | None = None,
    normalize_weights: bool = False,
    reduction: Reduction = Reduction.MEAN,
) -> mx.array:
    """Computes weighted 2D landmark reprojection loss matching upstream semantics."""
    if robustifier is None:
        robustifier = L2Robustifier()

    lm_shape = predicted_2d.shape[:-1]
    if weights is None:
        eff_w = mx.ones(lm_shape, dtype=predicted_2d.dtype)
    else:
        eff_w = mx.broadcast_to(weights.astype(predicted_2d.dtype), lm_shape)

    valid = eff_w > 0.0
    if mask is not None:
        m = mask.astype(mx.bool_)
        while m.ndim < eff_w.ndim:
            m = m[..., None]
        valid = valid & mx.broadcast_to(m, lm_shape)
        eff_w = mx.where(valid, eff_w, 0.0)

    safe_target = mx.where(
        valid[..., None],
        mx.broadcast_to(target_2d, (*lm_shape, 2)),
        mx.stop_gradient(predicted_2d),
    )
    diff = predicted_2d - safe_target

    if normalize_weights:
        dist = safe_norm(diff, axis=-1)
        per_lm = robustifier(dist)
        if weights is None and mask is None:
            return _reduce(per_lm, mask=None, reduction=reduction)
        return _reduce(per_lm, mask=eff_w, reduction=reduction, epsilon=1e-8)

    coord_loss = robustifier(diff)
    weighted_coord = eff_w[..., None] * coord_loss
    if reduction == Reduction.NONE:
        return mx.mean(weighted_coord, axis=-1)
    return _reduce(weighted_coord, mask=valid[..., None], reduction=reduction)


@dataclasses.dataclass
class LandmarkReprojectionLoss:
    weight: float = 2.0
    name: str = "landmark_reprojection"
    weight_name: str | None = "landmark"
    robustifier: Robustifier = dataclasses.field(default_factory=L2Robustifier)
    normalize_weights: bool = False
    reduction: Reduction = Reduction.MEAN

    def __call__(
        self,
        *,
        predicted_2d: mx.array,
        target_2d: mx.array,
        weights: mx.array | None = None,
        mask: mx.array | None = None,
        **_: Any,
    ) -> mx.array:
        if self.weight <= 0.0:
            return mx.array(0.0, dtype=mx.float32)
        val = landmark_reprojection_loss(
            predicted_2d,
            target_2d,
            weights=weights,
            robustifier=self.robustifier,
            mask=mask,
            normalize_weights=self.normalize_weights,
            reduction=self.reduction,
        )
        return self.weight * val


# ---------------------------------------------------------------------------
# 2. Prior Losses (Identity, Expression, Pose)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class IdentityPriorLoss:
    weight: float = 1e-3
    name: str = "identity_prior"
    weight_name: str | None = None
    component_weights: mx.array | None = None
    reduction: Reduction = Reduction.MEAN

    @classmethod
    def from_gnm_npz(
        cls,
        gnm_data: Mapping[str, np.ndarray],
        *,
        weight: float = 1e-3,
        name: str = "identity_prior",
        region_weights: Mapping[str, float] | None = None,
    ) -> IdentityPriorLoss:
        """Builds IdentityPriorLoss with region weighting (default teeth: 100.0)."""
        active_rw = {"teeth": 100.0} if region_weights is None else dict(region_weights)
        basis = np.asarray(gnm_data["vertex_identity_basis"], dtype=np.float32)
        total_comps = basis.shape[0]
        comp_w = np.ones(total_comps, dtype=np.float32)
        matched: set[int] = set()

        id_names = [str(n) for n in gnm_data.get("identity_names", [])]
        for i, cname in enumerate(id_names[:total_comps]):
            for rname, rweight in active_rw.items():
                if rname.lower() in cname.lower():
                    comp_w[i] = float(rweight)
                    matched.add(i)

        vg_names = [str(n) for n in gnm_data.get("vertex_group_names", [])]
        vgs = gnm_data.get("vertex_groups")
        if vgs is not None and len(vg_names) > 0:
            vg_map = {n: vgs[idx] for idx, n in enumerate(vg_names)}
            total_disp = np.linalg.norm(basis, axis=(1, 2))
            for rname, rweight in active_rw.items():
                if rname in vg_map:
                    gmask = vg_map[rname] > 0.5
                    gdisp = np.linalg.norm(basis[:, gmask, :], axis=(1, 2))
                    for i in range(total_comps):
                        if (
                            i not in matched
                            and total_disp[i] > 1e-6
                            and gdisp[i] / total_disp[i] > 0.5
                        ):
                            comp_w[i] = float(rweight)

        return cls(
            weight=weight,
            name=name,
            component_weights=mx.array(comp_w, dtype=mx.float32),
        )

    def __call__(self, *, identity: mx.array, **_: Any) -> mx.array:
        if self.weight <= 0.0:
            return mx.array(0.0, dtype=mx.float32)
        sq = identity * identity
        if self.component_weights is not None:
            sq = sq * self.component_weights.astype(identity.dtype)
        return self.weight * _reduce(sq, reduction=self.reduction)


@dataclasses.dataclass
class ExpressionPriorLoss:
    weight: float = 5e-2
    name: str = "expression_prior"
    weight_name: str | None = None
    reduction: Reduction = Reduction.MEAN

    def __call__(self, *, expression: mx.array, **_: Any) -> mx.array:
        if self.weight <= 0.0:
            return mx.array(0.0, dtype=mx.float32)
        sq = expression * expression
        return self.weight * _reduce(sq, reduction=self.reduction)


@dataclasses.dataclass
class JointPosePriorLoss:
    weight: float = 1e-1
    name: str = "pose_prior"
    weight_name: str | None = None
    joint_indices: tuple[int, ...] = (1,)
    joint_weights: tuple[float, ...] = (1.0,)
    reduction: Reduction = Reduction.MEAN

    @classmethod
    def from_names(
        cls,
        joint_names: Sequence[str],
        *,
        weight: float = 1e-1,
        name: str = "pose_prior",
    ) -> JointPosePriorLoss:
        names = [str(n) for n in joint_names]
        target = "head" if "head" in names else ("neck" if "neck" in names else None)
        if target is None:
            return cls(weight=weight, name=name, joint_indices=(), joint_weights=())
        return cls(
            weight=weight,
            name=name,
            joint_indices=(names.index(target),),
            joint_weights=(1.0,),
        )

    def __call__(self, *, rotations: mx.array, **_: Any) -> mx.array:
        if self.weight <= 0.0 or len(self.joint_indices) == 0:
            return mx.array(0.0, dtype=mx.float32)
        idx = mx.array(self.joint_indices, dtype=mx.int32)
        jw = mx.array(self.joint_weights, dtype=rotations.dtype)
        selected = mx.take(rotations, idx, axis=-2)
        w_sq = jw[..., None] * (selected * selected)
        if self.reduction == Reduction.SUM:
            return self.weight * mx.sum(w_sq)
        active = max(sum(1 for w in self.joint_weights if w > 0.0), 1)
        per_sample = mx.sum(w_sq, axis=(-2, -1)) / (active * 3.0)
        return self.weight * mx.mean(per_sample)


# ---------------------------------------------------------------------------
# 3. Sticky Lips Loss
# ---------------------------------------------------------------------------

# Exact vertex index loops from gnm/prediction/fitter/losses/sticky_lips.py
LIP_EDGE_LOOPS: np.ndarray = np.array(
    [
        [10701, 10699, 10697, 10694, 10695, 11884, 11912, 11856],
        [10700, 10698, 10696, 10693, 10692, 11885, 11913, 11857],
        [10714, 10793, 10794, 10738, 10737, 11887, 11915, 11859],
        [10715, 10792, 10795, 10740, 10741, 11888, 11916, 11860],
        [10716, 10790, 10796, 10744, 10743, 11890, 11918, 11862],
        [10717, 10791, 10797, 10746, 10747, 11892, 11920, 11864],
        [10720, 10799, 10798, 10750, 10749, 11894, 11922, 11866],
        [10719, 10800, 10802, 10767, 10768, 11906, 11934, 11878],
        [10718, 10801, 10803, 10765, 10764, 11904, 11932, 11876],
        [10733, 10806, 10805, 10762, 10761, 11902, 11930, 11874],
        [10732, 10807, 10804, 10758, 10759, 11900, 11928, 11872],
        [10731, 10779, 10777, 10752, 10753, 11897, 11924, 11868],
        [10734, 10778, 10776, 10755, 10754, 11896, 11925, 11869],
        [10711, 10710, 10709, 10708, 10707, 11880, 11908, 11852],
        [12276, 12272, 12285, 12282, 12275, 12277, 12278, 12348],
        [4583, 4582, 4581, 4580, 4579, 5752, 5780, 5724],
        [4606, 4650, 4648, 4627, 4626, 5768, 5797, 5741],
        [4603, 4651, 4649, 4624, 4625, 5769, 5796, 5740],
        [4604, 4679, 4676, 4630, 4631, 5772, 5800, 5744],
        [4605, 4678, 4677, 4634, 4633, 5774, 5802, 5746],
        [4590, 4673, 4675, 4637, 4636, 5776, 5804, 5748],
        [4591, 4672, 4674, 4639, 4640, 5778, 5806, 5750],
        [4592, 4671, 4670, 4622, 4621, 5766, 5794, 5738],
        [4589, 4663, 4669, 4618, 4619, 5764, 5792, 5736],
        [4588, 4662, 4668, 4616, 4615, 5762, 5790, 5734],
        [4587, 4664, 4667, 4612, 4613, 5760, 5788, 5732],
        [4586, 4665, 4666, 4610, 4609, 5759, 5787, 5731],
        [4572, 4570, 4568, 4565, 4564, 5757, 5785, 5729],
        [4573, 4571, 4569, 4566, 4567, 5756, 5784, 5728],
        [5155, 5156, 5157, 5158, 4608, 5754, 5783, 5727],
        [4602, 4699, 4693, 4653, 4607, 5755, 5782, 5726],
        [4597, 4696, 4694, 4652, 4611, 5758, 5786, 5730],
        [4596, 4695, 4698, 4654, 4614, 5761, 5789, 5733],
        [4601, 4697, 4680, 4655, 4617, 5763, 5791, 5735],
        [4600, 4682, 4681, 4656, 4620, 5765, 5793, 5737],
        [4599, 4683, 4684, 4657, 4623, 5767, 5795, 5739],
        [4598, 4685, 4686, 4658, 4641, 5779, 5807, 5751],
        [4595, 4687, 4688, 4659, 4638, 5777, 5805, 5749],
        [4594, 4690, 4689, 4660, 4635, 5775, 5803, 5747],
        [4593, 4691, 4692, 4661, 4632, 5773, 5801, 5745],
        [4585, 4643, 4645, 4647, 4628, 5770, 5799, 5743],
        [4584, 4642, 4644, 4646, 4629, 5771, 5798, 5742],
        [4574, 4575, 4576, 4577, 4578, 5753, 5781, 5725],
        [12270, 12284, 12271, 12280, 12281, 12265, 12264, 12347],
        [10702, 10703, 10704, 10705, 10706, 11881, 11909, 11853],
        [10712, 10770, 10772, 10774, 10757, 11899, 11926, 11870],
        [10713, 10771, 10773, 10775, 10756, 11898, 11927, 11871],
        [10721, 10819, 10820, 10789, 10760, 11901, 11929, 11873],
        [10722, 10818, 10817, 10788, 10763, 11903, 11931, 11875],
        [10723, 10815, 10816, 10787, 10766, 11905, 11933, 11877],
        [10726, 10813, 10814, 10786, 10769, 11907, 11935, 11879],
        [10727, 10811, 10812, 10785, 10751, 11895, 11923, 11867],
        [10728, 10810, 10809, 10784, 10748, 11893, 11921, 11865],
        [10729, 10825, 10808, 10783, 10745, 11891, 11919, 11863],
        [10724, 10823, 10826, 10782, 10742, 11889, 11917, 11861],
        [10725, 10824, 10822, 10780, 10739, 11886, 11914, 11858],
        [10730, 10827, 10821, 10781, 10735, 11883, 11910, 11854],
        [11283, 11284, 11285, 11286, 10736, 11882, 11911, 11855],
    ],
    dtype=np.int32,
).T

_HALF_LIP_LOOP_WIDTH = LIP_EDGE_LOOPS.shape[1] // 2
DEFAULT_UPPER_LIP_GRID_INDICES: np.ndarray = LIP_EDGE_LOOPS[1:-2, :_HALF_LIP_LOOP_WIDTH][:, 5:-5]
DEFAULT_LOWER_LIP_GRID_INDICES: np.ndarray = LIP_EDGE_LOOPS[1:-2, _HALF_LIP_LOOP_WIDTH:][:, 5:-5]


def sticky_lips_loss(
    vertices: mx.array,
    triangles: mx.array,
    upper_lip_indices: mx.array,
    lower_lip_indices: mx.array,
    *,
    gap_size: float = 0.0015,
    reduction: Reduction = Reduction.MEAN,
) -> mx.array:
    """Smooth-ramp sticky lips penalty scaled by 2.0 (detached correspondences)."""
    hu, wu = upper_lip_indices.shape
    hl, wl = lower_lip_indices.shape
    batch_dims = vertices.shape[:-2]

    # Flatten batch dims to a single dimension B for simple indexing.
    v_b = vertices.reshape(-1, vertices.shape[-2], 3)
    bsz = v_b.shape[0]
    v_det = mx.stop_gradient(v_b)

    up_flat_idx = upper_lip_indices.reshape(-1)
    lo_flat_idx = lower_lip_indices.reshape(-1)

    up_det = mx.take(v_det, up_flat_idx, axis=1)  # (B, Hu*Wu, 3)
    lo_det = mx.take(v_det, lo_flat_idx, axis=1)  # (B, Hl*Wl, 3)

    diff = up_det[:, :, None, :] - lo_det[:, None, :, :]
    dists_sq = mx.sum(diff * diff, axis=-1)  # (B, Hu*Wu, Hl*Wl)
    dists_grid = dists_sq.reshape(bsz, hu, wu, hl, wl)

    min_lo = mx.min(dists_grid, axis=(3, 4))  # (B, Hu, Wu)
    min_up = mx.min(dists_grid, axis=(1, 2))  # (B, Hl, Wl)
    closest_up_row = mx.argmin(min_lo, axis=1)  # (B, Wu)
    closest_lo_row = mx.argmin(min_up, axis=1)  # (B, Wl)

    b_idx_u = mx.arange(bsz)[:, None]
    w_idx_u = mx.arange(wu)[None, :]
    d_up_peak = dists_grid[b_idx_u, closest_up_row, w_idx_u].reshape(bsz, wu, hl * wl)
    closest_lo_pt = mx.argmin(d_up_peak, axis=-1)  # (B, Wu)

    b_idx_l = mx.arange(bsz)[:, None]
    w_idx_l = mx.arange(wl)[None, :]
    d_lo_peak = dists_grid.transpose(0, 3, 4, 1, 2)[
        b_idx_l, closest_lo_row, w_idx_l
    ].reshape(bsz, wl, hu * wu)
    closest_up_pt = mx.argmin(d_lo_peak, axis=-1)  # (B, Wl)

    # Differentiable normals & point-to-plane distances
    normals = compute_vertex_normals(v_b, triangles)  # (B, V, 3)
    up_pts_flat = mx.take(v_b, up_flat_idx, axis=1)  # (B, Hu*Wu, 3)
    lo_pts_flat = mx.take(v_b, lo_flat_idx, axis=1)  # (B, Hl*Wl, 3)
    up_nrm_flat = mx.take(normals, up_flat_idx, axis=1)
    lo_nrm_flat = mx.take(normals, lo_flat_idx, axis=1)

    up_pts_grid = up_pts_flat.reshape(bsz, hu, wu, 3)
    lo_pts_grid = lo_pts_flat.reshape(bsz, hl, wl, 3)

    up_peak_pts = up_pts_grid[b_idx_u, closest_up_row, w_idx_u]  # (B, Wu, 3)
    lo_closest_pts = lo_pts_flat[b_idx_u, closest_lo_pt]
    lo_closest_nrm = lo_nrm_flat[b_idx_u, closest_lo_pt]

    lo_peak_pts = lo_pts_grid[b_idx_l, closest_lo_row, w_idx_l]  # (B, Wl, 3)
    up_closest_pts = up_pts_flat[b_idx_l, closest_up_pt]
    up_closest_nrm = up_nrm_flat[b_idx_l, closest_up_pt]

    up_dist = point_to_plane_distance(up_peak_pts, lo_closest_pts, lo_closest_nrm)
    lo_dist = point_to_plane_distance(lo_peak_pts, up_closest_pts, up_closest_nrm)

    up_pen = smooth_ramp(up_dist, 0.0, gap_size)
    lo_pen = smooth_ramp(lo_dist, 0.0, gap_size)
    penalties = 2.0 * mx.stack([up_pen, lo_pen], axis=-1)
    if reduction == Reduction.NONE:
        return penalties.reshape(*batch_dims, wu, 2)
    return _reduce(penalties, reduction=reduction)


@dataclasses.dataclass
class StickyLipsLoss:
    weight: float = 1e-3
    name: str = "sticky_lips"
    weight_name: str | None = None
    triangles: mx.array = dataclasses.field(
        default_factory=lambda: mx.zeros((0, 3), dtype=mx.int32)
    )
    upper_lip_indices: mx.array = dataclasses.field(
        default_factory=lambda: mx.array(DEFAULT_UPPER_LIP_GRID_INDICES, dtype=mx.int32)
    )
    lower_lip_indices: mx.array = dataclasses.field(
        default_factory=lambda: mx.array(DEFAULT_LOWER_LIP_GRID_INDICES, dtype=mx.int32)
    )
    gap_size: float = 0.0015
    reduction: Reduction = Reduction.MEAN

    @classmethod
    def from_gnm_npz(
        cls,
        gnm_data: Mapping[str, np.ndarray],
        *,
        weight: float = 1e-3,
        name: str = "sticky_lips",
        gap_size: float = 0.0015,
    ) -> StickyLipsLoss:
        lip_verts = np.union1d(
            DEFAULT_UPPER_LIP_GRID_INDICES.ravel(),
            DEFAULT_LOWER_LIP_GRID_INDICES.ravel(),
        )
        tris = np.asarray(gnm_data["triangles"], dtype=np.int32)
        incident = np.any(np.isin(tris, lip_verts), axis=-1)
        return cls(
            weight=weight,
            name=name,
            triangles=mx.array(tris[incident], dtype=mx.int32),
            upper_lip_indices=mx.array(DEFAULT_UPPER_LIP_GRID_INDICES, dtype=mx.int32),
            lower_lip_indices=mx.array(DEFAULT_LOWER_LIP_GRID_INDICES, dtype=mx.int32),
            gap_size=float(gap_size),
        )

    def __call__(self, *, vertices: mx.array, **_: Any) -> mx.array:
        if self.weight <= 0.0 or self.triangles.shape[0] == 0:
            return mx.array(0.0, dtype=mx.float32)
        return self.weight * sticky_lips_loss(
            vertices,
            self.triangles,
            self.upper_lip_indices,
            self.lower_lip_indices,
            gap_size=self.gap_size,
            reduction=self.reduction,
        )


# ---------------------------------------------------------------------------
# 4. Eyeball Collision Loss
# ---------------------------------------------------------------------------


@enum.unique
class CollisionKind(enum.Enum):
    CONTACT = "contact"
    INTERSECTION = "intersection"
    THICKNESS = "thickness"


_SCLERA_SIDE_INDICES: Final[Mapping[str, tuple[int, int]]] = {
    "left": (17094, 17067),
    "right": (17480, 17453),
}
_CORNEAL_APEX_INDEX: Final[Mapping[str, int]] = {"left": 17303, "right": 17689}
_LIMBUS_POINT_INDEX: Final[Mapping[str, int]] = {"left": 17179, "right": 17565}
_COLLISION_VERTEX_GROUP: Final[Mapping[CollisionKind, str]] = {
    CollisionKind.CONTACT: "eyelid_shrinkwrap",
    CollisionKind.INTERSECTION: "eyelid_keepabove",
    CollisionKind.THICKNESS: "eyelid_thickness",
}
_DEFAULT_EYE_OFFSET: Final[Mapping[CollisionKind, float]] = {
    CollisionKind.CONTACT: -0.0002,
    CollisionKind.INTERSECTION: 0.001,
    CollisionKind.THICKNESS: 0.0005,
}


@dataclasses.dataclass
class EyeballSurfaceDistanceData:
    sclera_side_indices: mx.array
    corneal_apex_index: int
    limbus_point_index: int
    check_indices: mx.array
    collision_kind: CollisionKind
    offset: float


@dataclasses.dataclass
class EyeballCollisionLoss:
    weight: float = 1e5
    name: str = "eyeball_collision"
    weight_name: str | None = None
    eyeball_surface_data: tuple[EyeballSurfaceDistanceData, ...] = ()
    reduction: Reduction = Reduction.MEAN

    @classmethod
    def from_vertex_groups(
        cls,
        vg_map: Mapping[str, np.ndarray],
        *,
        collision_kind: CollisionKind = CollisionKind.CONTACT,
        offset: float | None = None,
        weight: float = 1e5,
        name: str = "eyeball_collision",
    ) -> EyeballCollisionLoss:
        group_name = _COLLISION_VERTEX_GROUP[collision_kind]
        all_check = np.nonzero(vg_map[group_name] > 0.5)[0].astype(np.int32)
        resolved_offset = _DEFAULT_EYE_OFFSET[collision_kind] if offset is None else offset

        data_list: list[EyeballSurfaceDistanceData] = []
        for side in ("left", "right"):
            side_idx = np.nonzero(vg_map[side] > 0.5)[0].astype(np.int32)
            check_idx = np.intersect1d(side_idx, all_check)
            data_list.append(
                EyeballSurfaceDistanceData(
                    sclera_side_indices=mx.array(_SCLERA_SIDE_INDICES[side], dtype=mx.int32),
                    corneal_apex_index=_CORNEAL_APEX_INDEX[side],
                    limbus_point_index=_LIMBUS_POINT_INDEX[side],
                    check_indices=mx.array(check_idx, dtype=mx.int32),
                    collision_kind=collision_kind,
                    offset=float(resolved_offset),
                )
            )
        return cls(
            weight=weight,
            name=name,
            eyeball_surface_data=tuple(data_list),
        )

    def __call__(self, *, vertices: mx.array, **_: Any) -> mx.array:
        if self.weight <= 0.0 or not self.eyeball_surface_data:
            return mx.array(0.0, dtype=mx.float32)

        all_sq: list[mx.array] = []
        for data in self.eyeball_surface_data:
            sclera_sides = mx.take(vertices, data.sclera_side_indices, axis=-2)
            limbus_pt = vertices[..., data.limbus_point_index, :]
            corneal_apex = vertices[..., data.corneal_apex_index, :]

            sclera_center = mx.mean(sclera_sides, axis=-2)
            sclera_stretch = sclera_sides[..., 0, :] - sclera_sides[..., 1, :]
            sclera_radius = safe_norm(sclera_stretch, axis=-1) / 2.0

            cornea_vec = corneal_apex - sclera_center
            cornea_offset = safe_norm(cornea_vec, axis=-1)
            cornea_bulge = cornea_offset - sclera_radius

            optical_axis = safe_normalize(cornea_vec, axis=-1)
            limbus_axis = safe_normalize(limbus_pt - sclera_center, axis=-1)
            limbus_angle, limbus_cos = safe_angle_between_vectors(optical_axis, limbus_axis)

            check_pts = mx.take(vertices, data.check_indices, axis=-2)
            check_vecs = check_pts - sclera_center[..., None, :]
            check_dists = safe_norm(check_vecs, axis=-1)
            check_dirs = safe_normalize(check_vecs, axis=-1)
            check_angles, check_cos = safe_angle_between_vectors(
                check_dirs, optical_axis[..., None, :]
            )

            safe_limbus_angle = mx.where(limbus_angle <= 0.0, 1.0, limbus_angle)
            bulge_cos = mx.cos(check_angles / safe_limbus_angle[..., None] * math.pi)
            bulge_offset = mx.where(
                limbus_angle[..., None] <= 0.0,
                0.0,
                (1.0 + bulge_cos) / 2.0 * cornea_bulge[..., None],
            )
            surface_offsets = mx.broadcast_to(sclera_radius[..., None], check_cos.shape)
            surface_offsets = mx.where(
                limbus_cos[..., None] < check_cos,
                surface_offsets + bulge_offset,
                surface_offsets,
            )

            errors = data.offset + surface_offsets - check_dists
            if data.collision_kind == CollisionKind.INTERSECTION:
                errors = mx.maximum(errors, 0.0)
            elif data.collision_kind == CollisionKind.THICKNESS:
                errors = mx.minimum(errors, 0.0)
            all_sq.append(errors * errors)

        sq_errors = mx.concatenate(all_sq, axis=-1)
        return self.weight * _reduce(sq_errors, reduction=self.reduction)


# ---------------------------------------------------------------------------
# 5. Convex Hull Intersection Loss (Teeth & Tongue)
# ---------------------------------------------------------------------------


def _compute_outward_convex_hull_triangles(
    group_vertices: np.ndarray,
    group_indices: np.ndarray,
) -> np.ndarray:
    hull = spatial.ConvexHull(group_vertices)
    simplices = np.asarray(hull.simplices, dtype=np.int32).copy()
    centroid = np.mean(group_vertices[np.unique(simplices)], axis=0)
    v0 = group_vertices[simplices[:, 0]]
    v1 = group_vertices[simplices[:, 1]]
    v2 = group_vertices[simplices[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    outward_dots = np.sum(face_normals * (v0 - centroid), axis=-1)
    inward = outward_dots < 0.0
    simplices[inward, 1], simplices[inward, 2] = (
        simplices[inward, 2].copy(),
        simplices[inward, 1].copy(),
    )
    return group_indices[simplices]


def _furthest_point_sample(points: np.ndarray, count: int) -> np.ndarray:
    n = points.shape[0]
    if count >= n:
        return np.arange(n, dtype=np.int32)
    if count <= 1:
        return np.array([0], dtype=np.int32)
    dists = spatial.distance.cdist(points, points, metric="euclidean")
    i0, i1 = divmod(int(np.argmax(dists)), n)
    selected = [int(i0), int(i1)]
    min_d = np.minimum(dists[:, i0], dists[:, i1])
    while len(selected) < count:
        nxt = int(np.argmax(min_d))
        selected.append(nxt)
        min_d = np.minimum(min_d, dists[:, nxt])
    return np.asarray(selected, dtype=np.int32)


def convex_hull_signed_distance(
    vertices: mx.array,
    hull_triangles: mx.array,
    query_points: mx.array,
    hull_vertex_indices: mx.array,
) -> mx.array:
    """Signed distance from ``query_points`` to a deformed convex hull."""
    plane_v0 = mx.take(vertices, hull_triangles[:, 0], axis=-2)
    plane_v1 = mx.take(vertices, hull_triangles[:, 1], axis=-2)
    plane_v2 = mx.take(vertices, hull_triangles[:, 2], axis=-2)
    hull_pts = mx.take(vertices, hull_vertex_indices, axis=-2)

    edge_1 = plane_v1 - plane_v0
    edge_2 = plane_v2 - plane_v0
    min_sq = _F32_EPS * _F32_EPS
    unit_e1 = safe_normalize(edge_1, axis=-1)
    unit_e2 = safe_normalize(edge_2, axis=-1)
    raw_normals = _cross(unit_e1, unit_e2)
    degenerate = (
        (mx.sum(edge_1 * edge_1, axis=-1) <= min_sq)
        | (mx.sum(edge_2 * edge_2, axis=-1) <= min_sq)
        | (mx.sum(raw_normals * raw_normals, axis=-1) <= min_sq)
    )
    normals = safe_normalize(raw_normals, axis=-1)

    centroid = mx.mean(hull_pts, axis=-2)
    outward_dots = mx.sum(normals * (plane_v0 - centroid[..., None, :]), axis=-1)
    outward_sign = mx.where(outward_dots < 0.0, -1.0, 1.0)
    normals = normals * outward_sign[..., None]

    support = mx.max(mx.einsum("...ti,...ui->...tu", normals, hull_pts), axis=-1)
    signed_all = (
        mx.einsum("...ti,...qi->...qt", normals, query_points) - support[..., None, :]
    )
    signed_all = mx.where(degenerate[..., None, :], -1e9, signed_all)
    all_deg = mx.all(degenerate, axis=-1, keepdims=True)
    return mx.where(all_deg, 0.0, mx.max(signed_all, axis=-1))


@dataclasses.dataclass
class ConvexHullIntersectionLoss:
    weight: float = 1e5
    name: str = "convex_hull_intersection"
    weight_name: str | None = None
    hull_triangles: mx.array = dataclasses.field(
        default_factory=lambda: mx.zeros((0, 3), dtype=mx.int32)
    )
    hull_vertex_indices: mx.array = dataclasses.field(
        default_factory=lambda: mx.zeros((0,), dtype=mx.int32)
    )
    query_indices: mx.array = dataclasses.field(
        default_factory=lambda: mx.zeros((0,), dtype=mx.int32)
    )
    padding: float = 0.002
    reduction: Reduction = Reduction.MEAN

    @classmethod
    def from_vertex_groups(
        cls,
        template_vertices: np.ndarray,
        vg_map: Mapping[str, np.ndarray],
        *,
        hull_group: str,
        query_groups: Sequence[str],
        query_point_count: int = 400,
        padding: float = 0.002,
        weight: float = 1e5,
        name: str = "convex_hull_intersection",
        weight_name: str | None = None,
    ) -> ConvexHullIntersectionLoss:
        verts = np.asarray(template_vertices, dtype=np.float32)
        hull_idx = np.nonzero(vg_map[hull_group] > 0.5)[0].astype(np.int32)
        hull_tris = _compute_outward_convex_hull_triangles(verts[hull_idx], hull_idx)
        unique_hull = np.unique(hull_tris).astype(np.int32)

        q_mask = np.zeros(verts.shape[0], dtype=bool)
        for qg in query_groups:
            if qg in vg_map:
                q_mask |= vg_map[qg] > 0.5
        q_idx = np.nonzero(q_mask)[0].astype(np.int32)
        if len(q_idx) > query_point_count:
            local = _furthest_point_sample(verts[q_idx], query_point_count)
            q_idx = q_idx[local]

        return cls(
            weight=weight,
            name=name,
            weight_name=weight_name,
            hull_triangles=mx.array(hull_tris, dtype=mx.int32),
            hull_vertex_indices=mx.array(unique_hull, dtype=mx.int32),
            query_indices=mx.array(q_idx, dtype=mx.int32),
            padding=float(padding),
        )

    def __call__(self, *, vertices: mx.array, **_: Any) -> mx.array:
        if self.weight <= 0.0 or self.hull_triangles.shape[0] == 0:
            return mx.array(0.0, dtype=mx.float32)
        query_pts = mx.take(vertices, self.query_indices, axis=-2)
        sd = convex_hull_signed_distance(
            vertices, self.hull_triangles, query_pts, self.hull_vertex_indices
        )
        pen = mx.minimum(sd - self.padding, 0.0)
        return self.weight * _reduce(pen * pen, reduction=self.reduction)


# ---------------------------------------------------------------------------
# Builder & Total Loss Evaluation
# ---------------------------------------------------------------------------


def load_vertex_groups_map(
    gnm_data: Mapping[str, np.ndarray],
    vertex_groups_dir: Path | str | None = None,
) -> dict[str, np.ndarray]:
    """Combines vertex groups from ``gnm_head.npz`` and fitter ``.npz`` files."""
    vg_map: dict[str, np.ndarray] = {}
    vg_names = [str(n) for n in gnm_data.get("vertex_group_names", [])]
    vgs = gnm_data.get("vertex_groups")
    if vgs is not None:
        for i, name in enumerate(vg_names):
            vg_map[name] = np.asarray(vgs[i], dtype=np.float32)

    vg_dir = Path(vertex_groups_dir) if vertex_groups_dir else _DEFAULT_VERTEX_GROUPS_DIR
    if vg_dir.is_dir():
        for npz_path in sorted(vg_dir.glob("*.npz")):
            gname = npz_path.stem
            with np.load(npz_path, allow_pickle=True) as z:
                if gname in z.files:
                    vg_map[gname] = np.asarray(z[gname], dtype=np.float32)
    return vg_map


def build_face_loss(
    gnm_npz_path: str | Path,
    *,
    vertex_groups_dir: str | Path | None = None,
    include_anatomical_terms: bool = True,
    overrides: Mapping[str, float] | None = None,
    disabled_terms: Sequence[str] = (),
) -> tuple[Any, ...]:
    """Builds the canonical single-image GNM face fitting loss terms in pure MLX."""
    with np.load(Path(gnm_npz_path).expanduser(), allow_pickle=True) as z:
        gnm_data = {k: z[k] for k in z.files}

    vg_map = load_vertex_groups_map(gnm_data, vertex_groups_dir=vertex_groups_dir)
    template_vertices = np.asarray(gnm_data["template_vertex_positions"], dtype=np.float32)
    joint_names = [str(n) for n in gnm_data["joint_names"]]

    terms: list[Any] = [
        LandmarkReprojectionLoss(name="landmark_reprojection", weight=2.0),
        IdentityPriorLoss.from_gnm_npz(gnm_data, weight=1e-3, name="identity_prior"),
        ExpressionPriorLoss(name="expression_prior", weight=5e-2),
        JointPosePriorLoss.from_names(joint_names, weight=1e-1, name="pose_prior"),
    ]

    if include_anatomical_terms:
        terms.append(
            StickyLipsLoss.from_gnm_npz(gnm_data, weight=1e-3, name="sticky_lips")
        )
        if all(g in vg_map for g in ("eyelid_shrinkwrap", "eyelid_keepabove", "left", "right")):
            terms.append(
                EyeballCollisionLoss.from_vertex_groups(
                    vg_map,
                    collision_kind=CollisionKind.CONTACT,
                    weight=1e5,
                    name="eyeball_contact",
                )
            )
            terms.append(
                EyeballCollisionLoss.from_vertex_groups(
                    vg_map,
                    collision_kind=CollisionKind.INTERSECTION,
                    weight=1e5,
                    name="eyeball_intersection",
                )
            )

        mouth_query_groups = (
            "upper_lip_region",
            "lower_lip_region",
            "left_cheek_region",
            "right_cheek_region",
        )
        for candidates, term_name in (
            (("lower_teeth_and_gums", "lower_teeth"), "lower_teeth_intersection"),
            (("upper_teeth_and_gums", "upper_teeth"), "upper_teeth_intersection"),
        ):
            resolved = next((c for c in candidates if c in vg_map), None)
            if resolved is not None:
                terms.append(
                    ConvexHullIntersectionLoss.from_vertex_groups(
                        template_vertices,
                        vg_map,
                        hull_group=resolved,
                        query_groups=mouth_query_groups,
                        query_point_count=_DEFAULT_TEETH_QUERY_POINT_COUNT,
                        weight=1e8,
                        weight_name="teeth_intersection",
                        name=term_name,
                    )
                )

        tongue_groups = [g for g in ("tongue_tip", "tongue_middle", "tongue_back") if g in vg_map]
        if not tongue_groups and "tongue" in vg_map:
            tongue_groups = ["tongue"]
        for group in tongue_groups:
            terms.append(
                ConvexHullIntersectionLoss.from_vertex_groups(
                    template_vertices,
                    vg_map,
                    hull_group=group,
                    query_groups=mouth_query_groups,
                    query_point_count=_DEFAULT_TONGUE_QUERY_POINT_COUNT,
                    weight=1e5,
                    weight_name="tongue_intersection",
                    name=f"{group}_intersection",
                )
            )

    return configure_loss_terms(
        terms,
        disabled_terms=disabled_terms,
        overrides=overrides,
    )


def configure_loss_terms(
    terms: Sequence[Any],
    *,
    disabled_terms: Sequence[str] = (),
    overrides: Mapping[str, float] | None = None,
) -> tuple[Any, ...]:
    """Filters disabled terms and applies ``term_name.weight`` / ``weight_name`` overrides."""
    disabled_set = set(disabled_terms)
    ov = dict(overrides) if overrides else {}
    configured: list[Any] = []
    for term in terms:
        if term.name in disabled_set:
            continue
        new_weight = None
        for key in (f"{term.name}.weight", term.name):
            if key in ov:
                new_weight = float(ov[key])
                break
        if new_weight is None and getattr(term, "weight_name", None) is not None:
            wn = term.weight_name
            for key in (f"{wn}.weight", wn):
                if key in ov:
                    new_weight = float(ov[key])
                    break
        if new_weight is not None:
            term = dataclasses.replace(term, weight=new_weight)
        configured.append(term)
    return tuple(configured)


def compute_total_loss(
    terms: Sequence[Any],
    *,
    predicted_2d: mx.array,
    target_2d: mx.array,
    landmark_weights: mx.array | None,
    vertices: mx.array,
    identity: mx.array,
    expression: mx.array,
    rotations: mx.array,
    mask: mx.array | None = None,
) -> tuple[mx.array, dict[str, mx.array]]:
    """Evaluates all loss terms and returns ``(total_loss, per_term_losses)``."""
    total = mx.array(0.0, dtype=mx.float32)
    per_term: dict[str, mx.array] = {}
    for term in terms:
        val = term(
            predicted_2d=predicted_2d,
            target_2d=target_2d,
            weights=landmark_weights,
            vertices=vertices,
            identity=identity,
            expression=expression,
            rotations=rotations,
            mask=mask,
        )
        per_term[term.name] = val
        total = total + val
    return total, per_term
