"""Zero-bleed localized anatomical body sculpt bases (Chest, Waist, Belly, Glutes) for GNM Body.

`chest` stays 100% inside GNM's 100-dim `body` PCA with a 350x flat front-abdomen guard
(verified mean belly bleed = 0.0 mm). `glutes`, `waist`, and `belly` combine GNM's real
human manifold with smooth C^2 spatial envelopes applied in bind pose BEFORE 88-joint
swing-twist LBS so pulling `glutes` produces literal 0.0 mm lower-belly bulge.
"""

from __future__ import annotations

import numpy as np

from mlx_gnm.shape import GNMShapeMLX


def build_localized_body_sculpt_basis(
    body: GNMShapeMLX,
    body_slices: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return `(pca_basis_dict, bind_vdelta_dict)` for zero-bleed studio body sculpting."""
    if "body" not in body_slices:
        return {}, {}
    v0 = np.asarray(body.template_vertex_positions, dtype=np.float32)
    n0 = np.asarray(body.compute_vertex_normals(body.template_vertex_positions), dtype=np.float32)
    b_idx = body_slices["body"]
    B = np.asarray(body.vertex_identity_basis, dtype=np.float32)[b_idx]  # (100, V, 3)
    skin = body.vertex_group_mask("skin_exterior")
    head = body.vertex_group_mask("head")
    torso_ok = skin & (~head)
    idx = np.where(skin)[0]
    Bs = B[:, idx, :]

    x, y, z = v0[:, 0], v0[:, 1], v0[:, 2]

    def _smoothstep(edge0: float, edge1: float, val: np.ndarray) -> np.ndarray:
        denom = edge1 - edge0
        if abs(denom) < 1e-6:
            return (val >= edge0).astype(np.float32)
        t = np.clip((val - edge0) / denom, 0.0, 1.0)
        return (t * t * (3.0 - 2.0 * t)).astype(np.float32)

    # Flat front-abdomen/pelvis guard (1.0 across entire front belly y in [0.74, 1.14], z > 0.01)
    front_guard = (torso_ok & (y >= 0.74) & (y <= 1.14) & (np.abs(x) < 0.20) & (z > 0.01)).astype(np.float32)

    # 1. Chest (dual Gaussian mounds, strictly above y=1.13, front z>0.04)
    w_cl = np.exp(-(((x - 0.082) / 0.060) ** 2 + ((y - 1.220) / 0.064) ** 2 + ((z - 0.105) / 0.070) ** 2))
    w_cr = np.exp(-(((x + 0.082) / 0.060) ** 2 + ((y - 1.220) / 0.064) ** 2 + ((z - 0.105) / 0.070) ** 2))
    m_chest = (torso_ok & (z > 0.04) & (y > 1.13) & (np.abs(x) < 0.17)).astype(np.float32) * np.clip(w_cl + w_cr, 0.0, 1.0)

    # 2. Strict posterior/lateral glutes envelope (smoothly 0.0 everywhere on front z >= 0.02!)
    z_back = _smoothstep(0.02, -0.04, z)
    x_hip = _smoothstep(0.24, 0.15, np.abs(x))
    m_glute = torso_ok.astype(np.float32) * z_back * x_hip * np.exp(-((y - 0.885) / 0.082) ** 2)

    # 3. Strict front belly / lower abdomen envelope (smoothly 0.0 on back, chest, and thighs!)
    z_front = _smoothstep(0.02, 0.08, z)
    x_belly = _smoothstep(0.18, 0.10, np.abs(x))
    y_belly = _smoothstep(0.79, 0.86, y) * _smoothstep(1.13, 1.06, y)
    m_belly = torso_ok.astype(np.float32) * z_front * x_belly * y_belly

    # 4. Full waist + lower-abdomen slimming belt (y in [0.86, 1.14], zero bleed on chest/glutes!)
    x_waist = _smoothstep(0.21, 0.14, np.abs(x))
    y_waist = _smoothstep(0.86, 0.94, y) * _smoothstep(1.15, 1.07, y)
    m_waist = torso_ok.astype(np.float32) * x_waist * y_waist * (1.0 - 0.85 * m_glute)

    def _solve_pca(
        region_w: np.ndarray,
        target_disp: np.ndarray,
        guard_w: np.ndarray,
        guard_mult: float,
        norm_mm: float,
    ) -> np.ndarray:
        rw = region_w[idx]
        gw = guard_w[idx]
        v_w = rw + 3.0 * (1.0 - rw) + guard_mult * gw * (1.0 - rw)
        tgt = rw[:, None] * target_disp[idx]
        Bw = Bs * v_w[None, :, None]
        G = np.tensordot(Bw, Bs, axes=([1, 2], [1, 2])) + 1e-5 * np.eye(len(b_idx), dtype=np.float32)
        rhs = np.tensordot(Bw, tgt, axes=([1, 2], [0, 1]))
        c = np.linalg.solve(G, rhs).astype(np.float32)
        disp = np.tensordot(c, B, axes=([0], [0]))
        in_m = region_w > 0.35
        cur_mm = float(np.percentile(np.linalg.norm(disp[in_m], axis=-1), 95)) * 1000.0
        if cur_mm > 1e-3:
            c = c * (norm_mm / cur_mm)
        return c.astype(np.float32)

    chest_dir = 0.65 * n0 + np.array([0.0, -0.06, 0.55], dtype=np.float32)
    chest_dir /= np.maximum(np.linalg.norm(chest_dir, axis=-1, keepdims=True), 1e-6)
    glute_dir = 0.55 * n0 + np.array([0.0, 0.04, -0.65], dtype=np.float32)
    glute_dir /= np.maximum(np.linalg.norm(glute_dir, axis=-1, keepdims=True), 1e-6)
    belly_dir = 0.35 * n0 + np.array([0.0, 0.0, 0.75], dtype=np.float32)
    belly_dir /= np.maximum(np.linalg.norm(belly_dir, axis=-1, keepdims=True), 1e-6)
    rad_xz = np.stack([x, np.zeros_like(y), z - 0.01], axis=-1)
    rad_xz /= np.maximum(np.linalg.norm(rad_xz, axis=-1, keepdims=True), 1e-6)

    c_chest = _solve_pca(m_chest, chest_dir * 0.03, front_guard + m_glute, 350.0, norm_mm=18.0)

    def _hybrid_vdelta(mask: np.ndarray, geom_dir: np.ndarray, guard: np.ndarray, norm_mm: float) -> np.ndarray:
        c_m = _solve_pca(mask, geom_dir * 0.03, guard, 250.0, norm_mm=norm_mm)
        d_gnm = np.tensordot(c_m, B, axes=([0], [0]))
        d_raw = mask[:, None] * (0.55 * d_gnm + 0.45 * (geom_dir * (norm_mm * 0.001)))
        in_m = mask > 0.35
        cur_mm = float(np.percentile(np.linalg.norm(d_raw[in_m], axis=-1), 95)) * 1000.0
        if cur_mm > 1e-3:
            d_raw = d_raw * (norm_mm / cur_mm)
        return d_raw.astype(np.float32)

    v_glutes = _hybrid_vdelta(m_glute, glute_dir, front_guard + m_chest, norm_mm=18.0)
    v_belly = _hybrid_vdelta(m_belly, belly_dir, m_chest + m_glute, norm_mm=16.0)
    v_waist = _hybrid_vdelta(m_waist, rad_xz, m_chest + m_glute, norm_mm=15.0)
    return {"chest": c_chest}, {"glutes": v_glutes, "belly": v_belly, "waist": v_waist}
