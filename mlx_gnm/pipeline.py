"""End-to-end pure-MLX GNM v4 pipeline and lightweight OpenCV preview renderer.

Pipeline stages:
  image + face box -> GLR (edge_xxs or vit_large) -> GMR (vit_large)
  -> GNMShapeMLX -> MLXFitter -> OpenXRMapperMLX

Zero dependency on jax, tensorflow, torch, ai_edge_litert, or Mitsuba/LLVM.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import time
from typing import Any

import cv2
import mlx.core as mx
import numpy as np

from mlx_gnm.fitter.losses import build_face_loss, project_pinhole
from mlx_gnm.fitter.mlx_fitter import MLXFitter, StageConfig, warmup_cosine_schedule
from mlx_gnm.models.glr_mlx import GLRMLX, compute_roi_from_box
from mlx_gnm.models.gmr_mlx import GMRMLX
from mlx_gnm.models.openxr_mlx import OpenXRMapperMLX
from mlx_gnm.shape.gnm_mlx import GNMShapeMLX


def _default_pinhole_intrinsics(width: int, height: int) -> np.ndarray:
  """Match GNM's default PinholeIntrinsics.from_image_sizes convention."""
  fov_deg = 50.0
  focal = max(width, height) / (2.0 * np.tan(np.deg2rad(fov_deg) * 0.5))
  return np.array(
      [[focal, 0.0, width * 0.5], [0.0, focal, height * 0.5], [0.0, 0.0, 1.0]],
      dtype=np.float32,
  )


def _crop_intrinsics(
    k_full: np.ndarray,
    src_top_left: np.ndarray,
    src_size: np.ndarray,
    dst_size: tuple[int, int],
) -> np.ndarray:
  sx = float(dst_size[0]) / float(src_size[0])
  sy = float(dst_size[1]) / float(src_size[1])
  tx = -float(src_top_left[0]) * sx
  ty = -float(src_top_left[1]) * sy
  t = np.array([[sx, 0.0, tx], [0.0, sy, ty], [0.0, 0.0, 1.0]], dtype=np.float32)
  return (t @ k_full).astype(np.float32)


def _load_landmark_indices(glr_dir: Path) -> np.ndarray:
  meta = json.loads((glr_dir / "metadata.json").read_text(encoding="utf-8"))
  return np.asarray(
      meta["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"],
      dtype=np.int32,
  )


@dataclasses.dataclass
class PipelineResult:
  landmarks_2d: np.ndarray          # (729, 2)
  landmark_sigmas: np.ndarray       # (729, 1)
  gmr_identity: np.ndarray          # (253,)
  gmr_expression: np.ndarray        # (383,)
  gmr_rotations: np.ndarray         # (4, 3)
  gmr_translation: np.ndarray       # (3,)
  fitted_identity: np.ndarray       # (253,)
  fitted_expression: np.ndarray     # (383,)
  fitted_rotations: np.ndarray      # (4, 3)
  fitted_translation: np.ndarray    # (3,)
  fitted_vertices: np.ndarray       # (V, 3)
  openxr_blendshapes: np.ndarray    # (68,)
  openxr_names: tuple[str, ...]
  init_rmse_px: float
  fitted_rmse_px: float
  stage_timings_ms: dict[str, float]
  peak_mlx_mb: float


class GNMPipeline:
  """Pure-MLX end-to-end GNM v4 monocular head reconstruction pipeline."""

  def __init__(
      self,
      *,
      root_dir: str | Path | None = None,
      glr_preset: str = "vit_large",
      shape_npz: str | Path | None = None,
      accelerator: str = "gpu",
  ) -> None:
    self.root_dir = Path(root_dir) if root_dir is not None else Path(__file__).resolve().parents[1]
    self.artifacts_dir = self.root_dir / "artifacts"
    self.glr_dir = self.artifacts_dir / f"glr_{glr_preset}"
    self.gmr_dir = self.artifacts_dir / "gmr_vit_large"
    self.openxr_dir = self.artifacts_dir / "openxr_expression_mapper"
    self.shape_npz = (
        Path(shape_npz)
        if shape_npz is not None
        else Path.home() / ".cache" / "gnm" / "models" / "v4_0" / "gnm_head.npz"
    )
    self.glr = GLRMLX.from_path(self.glr_dir, accelerator=accelerator)
    self.gmr = GMRMLX.from_path(self.gmr_dir, accelerator=accelerator)
    self.openxr = OpenXRMapperMLX.from_path(self.openxr_dir, accelerator=accelerator)
    self.shape = GNMShapeMLX.from_npz(self.shape_npz)
    self.landmark_indices_np = _load_landmark_indices(self.glr_dir)
    self.landmark_indices = mx.array(self.landmark_indices_np, dtype=mx.int32)
    self.losses = build_face_loss(self.shape_npz, include_anatomical_terms=True)

  def run(
      self,
      image: np.ndarray,
      box_center: np.ndarray,
      box_size: np.ndarray,
      *,
      camera_to_image_full: np.ndarray | None = None,
      camera_to_image_crop: np.ndarray | None = None,
      fitter_steps: int = 400,
      landmark_weights: np.ndarray | None = None,
  ) -> PipelineResult:
    h, w = image.shape[:2]
    if camera_to_image_full is None:
      camera_to_image_full = _default_pinhole_intrinsics(w, h)
    else:
      camera_to_image_full = np.asarray(camera_to_image_full, dtype=np.float32).reshape(3, 3)

    if camera_to_image_crop is None:
      gmr_tl, gmr_sz = compute_roi_from_box(
          box_center, box_size, roi_size=self.gmr.roi_size, expansion_factor=self.gmr.expansion_factor
      )
      camera_to_image_crop = _crop_intrinsics(camera_to_image_full, gmr_tl, gmr_sz, self.gmr.roi_size)

    mx.reset_peak_memory()
    timings: dict[str, float] = {}

    # 1. GLR: dense 2D landmarks
    t0 = time.perf_counter()
    lm_coords, lm_sigmas = self.glr.predict_from_box(image, box_center, box_size)
    timings["glr_ms"] = (time.perf_counter() - t0) * 1000.0

    # 2. GMR: initial 3D GNM head parameters
    t0 = time.perf_counter()
    gmr_out = self.gmr.predict_from_box(
        image,
        box_center,
        box_size,
        camera_to_image_crop=camera_to_image_crop,
    )
    timings["gmr_ms"] = (time.perf_counter() - t0) * 1000.0

    g_id = gmr_out["identity"][0]
    g_exp = gmr_out["expression"][0]
    g_rot = gmr_out["rotations"][0]
    g_tr = gmr_out["translation"][0]

    # 3. Shape forward (init RMSE)
    fl = mx.array([float(camera_to_image_full[0, 0]), float(camera_to_image_full[1, 1])], dtype=mx.float32)
    pp = mx.array([float(camera_to_image_full[0, 2]), float(camera_to_image_full[1, 2])], dtype=mx.float32)
    target_2d_np = lm_coords[0]
    target_2d = mx.array(target_2d_np, dtype=mx.float32)
    if landmark_weights is None:
      lm_w_np = np.ones((target_2d_np.shape[0],), dtype=np.float32)
    else:
      lm_w_np = np.asarray(landmark_weights, dtype=np.float32).reshape(-1)
    lm_w = mx.array(lm_w_np, dtype=mx.float32)

    t0 = time.perf_counter()
    init_verts = self.shape(
        mx.array(g_id), mx.array(g_exp), mx.array(g_rot), mx.array(g_tr)
    )
    init_2d = project_pinhole(mx.take(init_verts, self.landmark_indices, axis=0), fl, pp)
    mx.eval(init_2d)
    timings["shape_init_ms"] = (time.perf_counter() - t0) * 1000.0
    valid = lm_w_np > 0
    init_rmse = float(np.sqrt(np.mean(np.sum((np.asarray(init_2d) - target_2d_np) ** 2, axis=-1)[valid])))

    # 4. MLXFitter optimization
    fitter = MLXFitter(
        forward_fn=self.shape,
        landmark_indices=self.landmark_indices,
        losses=self.losses,
        stages=(
            StageConfig(
                name="full_fine_tuning",
                num_steps=fitter_steps,
                learning_rate=warmup_cosine_schedule(fitter_steps),
                b1=0.95,
                b2=0.99,
            ),
        ),
        compile_step=True,
    )
    t0 = time.perf_counter()
    fit_res = fitter.fit(
        identity=mx.array(g_id),
        expression=mx.array(g_exp),
        rotations=mx.array(g_rot),
        translation=mx.array(g_tr),
        target_landmarks_2d=target_2d,
        focal_length=fl,
        principal_point=pp,
        landmark_weights=lm_w,
    )
    fitted_verts_mx = self.shape(
        fit_res.identity, fit_res.expression, fit_res.rotations, fit_res.translation
    )
    fitted_2d = project_pinhole(mx.take(fitted_verts_mx, self.landmark_indices, axis=0), fl, pp)
    mx.eval(fitted_verts_mx, fitted_2d)
    timings["fitter_ms"] = (time.perf_counter() - t0) * 1000.0

    fitted_rmse = float(np.sqrt(np.mean(np.sum((np.asarray(fitted_2d) - target_2d_np) ** 2, axis=-1)[valid])))
    f_id = np.asarray(fit_res.identity, dtype=np.float32)
    f_exp = np.asarray(fit_res.expression, dtype=np.float32)
    f_rot = np.asarray(fit_res.rotations, dtype=np.float32)
    f_tr = np.asarray(fit_res.translation, dtype=np.float32)
    f_verts = np.asarray(fitted_verts_mx, dtype=np.float32)

    # 5. OpenXR 68 blendshapes
    t0 = time.perf_counter()
    openxr_bs = self.openxr.pca_to_openxr(f_exp)
    timings["openxr_ms"] = (time.perf_counter() - t0) * 1000.0

    peak_mb = mx.get_peak_memory() / (1024 * 1024)
    return PipelineResult(
        landmarks_2d=target_2d_np,
        landmark_sigmas=lm_sigmas[0],
        gmr_identity=g_id,
        gmr_expression=g_exp,
        gmr_rotations=g_rot,
        gmr_translation=g_tr,
        fitted_identity=f_id,
        fitted_expression=f_exp,
        fitted_rotations=f_rot,
        fitted_translation=f_tr,
        fitted_vertices=f_verts,
        openxr_blendshapes=openxr_bs,
        openxr_names=self.openxr.output_expression_names or (),
        init_rmse_px=init_rmse,
        fitted_rmse_px=fitted_rmse,
        stage_timings_ms=timings,
        peak_mlx_mb=peak_mb,
    )


def render_preview_png(
    image_rgb: np.ndarray,
    result: PipelineResult,
    triangles: np.ndarray,
    camera_to_image: np.ndarray,
    out_path: str | Path,
) -> Path:
  """Render lightweight side-by-side preview: Input | 729 Landmarks | 3D Mesh Overlay."""
  h, w = image_rgb.shape[:2]
  panel_input = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

  # Panel 2: 729 dense 2D landmarks
  panel_lm = panel_input.copy()
  for x, y in result.landmarks_2d:
    cv2.circle(panel_lm, (int(round(x)), int(round(y))), 1, (80, 255, 140), -1, lineType=cv2.LINE_AA)

  # Panel 3: Painter-sorted flat-shaded 3D head mesh overlay (zero Mitsuba/LLVM!)
  panel_mesh = panel_input.copy().astype(np.float32)
  v = result.fitted_vertices
  tris = np.asarray(triangles, dtype=np.int32)
  k = np.asarray(camera_to_image, dtype=np.float32).reshape(3, 3)
  fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]

  z = np.maximum(v[:, 2], 1e-4)
  u = v[:, 0] / z * fx + cx
  vv = v[:, 1] / z * fy + cy
  pts_2d = np.stack([u, vv], axis=-1)

  # Triangle normals & depth
  v0, v1, v2 = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
  normals = np.cross(v1 - v0, v2 - v0)
  n_norm = np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
  normals = normals / n_norm
  light = np.array([0.2, -0.3, -0.93], dtype=np.float32)
  light /= np.linalg.norm(light)
  ndotl = np.clip(np.abs(np.sum(normals * light[None, :], axis=-1)), 0.15, 1.0)
  tri_z = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
  # Filter back-facing or degenerate/far tris gently
  order = np.argsort(-tri_z)

  overlay = np.zeros_like(panel_input)
  mask = np.zeros((h, w), dtype=np.uint8)
  for idx in order:
    t_pts = np.round(pts_2d[tris[idx]]).astype(np.int32)
    if np.all(t_pts[:, 0] < 0) or np.all(t_pts[:, 0] >= w) or np.all(t_pts[:, 1] < 0) or np.all(t_pts[:, 1] >= h):
      continue
    shade = float(ndotl[idx])
    color = (int(195 * shade), int(175 * shade), int(145 * shade))  # warm clay BGR
    cv2.fillConvexPoly(overlay, t_pts, color)
    cv2.fillConvexPoly(mask, t_pts, 255)

  alpha = 0.72
  m = (mask > 0)[..., None].astype(np.float32)
  panel_mesh = panel_mesh * (1.0 - m * alpha) + overlay.astype(np.float32) * (m * alpha)
  panel_mesh = np.clip(panel_mesh, 0, 255).astype(np.uint8)

  # Labels
  label_font = cv2.FONT_HERSHEY_SIMPLEX
  for panel, text in (
      (panel_input, "Input"),
      (panel_lm, "GLR 729 Landmarks"),
      (panel_mesh, f"MLX Fit (RMSE {result.fitted_rmse_px:.2f}px)"),
  ):
    cv2.rectangle(panel, (0, 0), (w, 28), (20, 20, 20), -1)
    cv2.putText(panel, text, (8, 19), label_font, 0.52, (240, 240, 240), 1, cv2.LINE_AA)

  canvas = np.concatenate([panel_input, panel_lm, panel_mesh], axis=1)
  out = Path(out_path)
  out.parent.mkdir(parents=True, exist_ok=True)
  cv2.imwrite(str(out), canvas)
  return out
