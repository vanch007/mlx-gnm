"""Cross-topology dense barycentric correspondence between MHR (18,439) and GNM Body (37,105).

Once built at rest pose (MHR zero-pose <-> aligned GNM Body zero-pose), applying the
stored `(tri_indices, bary_weights)` to ANY frame's MHR vertices instantaneously yields
exact 1-to-1 3D target positions for every exterior skin vertex of GNM Body (head, torso,
arms, legs, AND all 10 fingers) with zero correspondence ambiguity.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import mlx.core as mx
import numpy as np

DEFAULT_CORRESPONDENCE_PATH = (
    Path(__file__).resolve().parents[2] / "artifacts" / "mhr_to_gnm_correspondence.npz"
)

# Exact 1-to-1 semantic joint correspondences (GNM Body 64-joint -> MHR 127-joint)
# verified directly against rest-pose 3D joint positions & parent hierarchies.
GNM_TO_MHR_JOINT_PAIRS: tuple[tuple[int, int, float], ...] = (
    (0, 1, 2.0),     # hips
    (2, 35, 1.5),    # spine_2
    (3, 36, 1.5),    # spine_3
    (4, 110, 2.5),   # neck
    (5, 113, 3.0),   # head
    (6, 124, 2.0),   # left_eye
    (7, 122, 2.0),   # right_eye
    (8, 38, 1.5),    # right_shoulder (clavicle)
    (9, 39, 3.0),    # right_arm
    (10, 40, 3.5),   # right_elbow
    (11, 42, 4.0),   # right_hand (wrist)
    # Right hand 5 fingers (thumb, index, middle, ring, pinky)
    (12, 60, 2.0), (13, 62, 2.0), (14, 63, 2.5), (15, 64, 3.0),
    (16, 56, 2.0), (17, 57, 2.0), (18, 58, 2.5), (19, 59, 3.0),
    (20, 52, 2.0), (21, 53, 2.0), (22, 54, 2.5), (23, 55, 3.0),
    (24, 48, 2.0), (25, 49, 2.0), (26, 50, 2.5), (27, 51, 3.0),
    (28, 44, 2.0), (29, 45, 2.0), (30, 46, 2.5), (31, 47, 3.0),
    # Left arm
    (32, 74, 1.5),   # left_shoulder (clavicle)
    (33, 75, 3.0),   # left_arm
    (34, 76, 3.5),   # left_elbow
    (35, 78, 4.0),   # left_hand (wrist)
    # Left hand 5 fingers
    (36, 96, 2.0), (37, 98, 2.0), (38, 99, 2.5), (39, 100, 3.0),
    (40, 92, 2.0), (41, 93, 2.0), (42, 94, 2.5), (43, 95, 3.0),
    (44, 88, 2.0), (45, 89, 2.0), (46, 90, 2.5), (47, 91, 3.0),
    (48, 84, 2.0), (49, 85, 2.0), (50, 86, 2.5), (51, 87, 3.0),
    (52, 80, 2.0), (53, 81, 2.0), (54, 82, 2.5), (55, 83, 3.0),
    # Legs
    (56, 18, 2.5),   # right_leg (hip)
    (57, 19, 3.0),   # right_knee
    (58, 20, 3.0),   # right_foot (ankle)
    (59, 24, 2.0),   # right_toe_base
    (60, 2, 2.5),    # left_leg (hip)
    (61, 3, 3.0),    # left_knee
    (62, 4, 3.0),    # left_foot (ankle)
    (63, 8, 2.0),    # left_toe_base
)


def mhr_to_gnm_world(verts: np.ndarray) -> np.ndarray:
    """Convert MHR OpenCV camera coords (X right, Y down, Z away) to GNM (X right, Y up, Z forward)."""
    out = np.asarray(verts, dtype=np.float32).copy()
    out[..., 1] = -out[..., 1]
    out[..., 2] = -out[..., 2]
    return out


def gnm_world_to_mhr(verts: np.ndarray) -> np.ndarray:
    """Inverse of `mhr_to_gnm_world` (exact involution)."""
    return mhr_to_gnm_world(verts)


def closest_point_on_triangles_batch(
    query_pts: np.ndarray,
    tri_v0: np.ndarray,
    tri_v1: np.ndarray,
    tri_v2: np.ndarray,
    tri_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact closest point + barycentric coords on candidate triangles per query point.

    Args:
        query_pts: (N, 3) query 3D points.
        tri_v0, tri_v1, tri_v2: (N, K, 3) candidate triangle vertices per query.
        tri_indices: (N, K) candidate triangle indices into MHR faces.

    Returns:
        best_tri: (N,) int32 best triangle index
        best_bary: (N, 3) float32 barycentric weights (sum to 1, >= 0)
        best_dist: (N,) float32 Euclidean distance in meters
    """
    # Standard Ericson Real-Time Collision Detection vectorized closest-point-on-triangle
    p = query_pts[:, None, :]  # (N, 1, 3)
    a, b, c = tri_v0, tri_v1, tri_v2
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = np.sum(ab * ap, axis=-1)
    d2 = np.sum(ac * ap, axis=-1)

    bp = p - b
    d3 = np.sum(ab * bp, axis=-1)
    d4 = np.sum(ac * bp, axis=-1)

    cp = p - c
    d5 = np.sum(ab * cp, axis=-1)
    d6 = np.sum(ac * cp, axis=-1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default interior coordinates
    denom = np.where(np.abs(va + vb + vc) > 1e-12, va + vb + vc, 1.0)
    v_int = vb / denom
    w_int = vc / denom
    u_int = 1.0 - v_int - w_int

    # Region checks (exact Voronoi partition of triangle)
    r_a = (d1 <= 0.0) & (d2 <= 0.0)
    r_b = (d3 >= 0.0) & (d4 <= d3)
    r_c = (d6 >= 0.0) & (d5 <= d6)

    r_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    v_ab = d1 / np.where(np.abs(d1 - d3) > 1e-12, d1 - d3, 1.0)

    r_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    w_ac = d2 / np.where(np.abs(d2 - d6) > 1e-12, d2 - d6, 1.0)

    r_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    w_bc = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) > 1e-12, (d4 - d3) + (d5 - d6), 1.0)

    u = u_int.copy()
    v = v_int.copy()
    w = w_int.copy()

    # Apply edge regions first, then vertex regions
    u = np.where(r_ab, 1.0 - v_ab, u)
    v = np.where(r_ab, v_ab, v)
    w = np.where(r_ab, 0.0, w)

    u = np.where(r_ac, 1.0 - w_ac, u)
    v = np.where(r_ac, 0.0, v)
    w = np.where(r_ac, w_ac, w)

    u = np.where(r_bc, 0.0, u)
    v = np.where(r_bc, 1.0 - w_bc, v)
    w = np.where(r_bc, w_bc, w)

    u = np.where(r_a, 1.0, u)
    v = np.where(r_a, 0.0, v)
    w = np.where(r_a, 0.0, w)

    u = np.where(r_b, 0.0, u)
    v = np.where(r_b, 1.0, v)
    w = np.where(r_b, 0.0, w)

    u = np.where(r_c, 0.0, u)
    v = np.where(r_c, 0.0, v)
    w = np.where(r_c, 1.0, w)

    u = np.clip(u, 0.0, 1.0)
    v = np.clip(v, 0.0, 1.0)
    w = np.clip(w, 0.0, 1.0)
    s = np.maximum(u + v + w, 1e-12)
    u, v, w = u / s, v / s, w / s

    closest = u[..., None] * a + v[..., None] * b + w[..., None] * c
    dists = np.linalg.norm(closest - p, axis=-1)  # (N, K)

    best_k = np.argmin(dists, axis=1)
    rows = np.arange(query_pts.shape[0])
    best_tri = tri_indices[rows, best_k].astype(np.int32)
    best_bary = np.stack([u[rows, best_k], v[rows, best_k], w[rows, best_k]], axis=-1).astype(np.float32)
    best_dist = dists[rows, best_k].astype(np.float32)
    return best_tri, best_bary, best_dist


@dataclasses.dataclass(frozen=True)
class MHRToGNMCorrespondence:
    """Dense barycentric map from MHR (18,439 verts, 36,874 faces) -> GNM Body exterior skin."""

    gnm_vertex_indices: np.ndarray    # (M,) int32 subset of GNM Body vertices (skin_exterior)
    mhr_face_v_indices: np.ndarray    # (M, 3) int32 vertex indices in MHR (0..18438)
    bary_weights: np.ndarray          # (M, 3) float32 barycentric weights
    vertex_weights: np.ndarray        # (M,) float32 semantic fitting importance (hands/head/body)
    rest_residual_m: np.ndarray       # (M,) float32 rest-pose alignment distance in meters
    rest_median_mm: float
    rest_p95_mm: float

    @classmethod
    def load(cls, path: str | Path | None = None) -> MHRToGNMCorrespondence:
        p = Path(path) if path is not None else DEFAULT_CORRESPONDENCE_PATH
        d = np.load(p)
        return cls(
            gnm_vertex_indices=d["gnm_vertex_indices"].astype(np.int32),
            mhr_face_v_indices=d["mhr_face_v_indices"].astype(np.int32),
            bary_weights=d["bary_weights"].astype(np.float32),
            vertex_weights=d["vertex_weights"].astype(np.float32),
            rest_residual_m=d["rest_residual_m"].astype(np.float32),
            rest_median_mm=float(d["rest_median_mm"]),
            rest_p95_mm=float(d["rest_p95_mm"]),
        )

    def save(self, path: str | Path | None = None) -> Path:
        p = Path(path) if path is not None else DEFAULT_CORRESPONDENCE_PATH
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            gnm_vertex_indices=self.gnm_vertex_indices,
            mhr_face_v_indices=self.mhr_face_v_indices,
            bary_weights=self.bary_weights,
            vertex_weights=self.vertex_weights,
            rest_residual_m=self.rest_residual_m,
            rest_median_mm=np.float32(self.rest_median_mm),
            rest_p95_mm=np.float32(self.rest_p95_mm),
        )
        return p

    def transfer_numpy(self, mhr_verts: np.ndarray) -> np.ndarray:
        """Map MHR vertices `(..., 18439, 3)` -> exact 1-to-1 GNM skin targets `(..., M, 3)`."""
        tri_pts = mhr_verts[..., self.mhr_face_v_indices, :]  # (..., M, 3, 3)
        return np.sum(tri_pts * self.bary_weights[..., None], axis=-2).astype(np.float32)

    def transfer_mlx(self, mhr_verts: mx.array) -> mx.array:
        """Pure-MLX batched transfer `(..., 18439, 3)` -> `(..., M, 3)`."""
        idx_mx = mx.array(self.mhr_face_v_indices, dtype=mx.int32)
        w_mx = mx.array(self.bary_weights, dtype=mhr_verts.dtype)
        tri_pts = mx.take(mhr_verts, idx_mx, axis=-2)  # (..., M, 3, 3)
        return mx.sum(tri_pts * w_mx[..., None], axis=-2)

    def subsample(self, count: int = 4096, seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Stratified subsample preserving high density on hands, head, and joints."""
        m = self.gnm_vertex_indices.shape[0]
        if count >= m:
            sel = np.arange(m, dtype=np.int32)
        else:
            rng = np.random.default_rng(seed)
            probs = self.vertex_weights / np.sum(self.vertex_weights)
            sel = np.sort(rng.choice(m, size=count, replace=False, p=probs)).astype(np.int32)
        return (
            self.gnm_vertex_indices[sel],
            self.mhr_face_v_indices[sel],
            self.bary_weights[sel],
            self.vertex_weights[sel],
        )
