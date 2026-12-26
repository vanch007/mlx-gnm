"""End-to-end pure-MLX GNM v4 pipeline test + preview PNG generation."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

from mlx_gnm.pipeline import GNMPipeline, render_preview_png

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "golden"
PREVIEW_OUT = ROOT / "benchmarks" / "preview_mlx_gnm.png"


def test_no_forbidden_imports() -> None:
  for mod in ("tensorflow", "jax", "jaxlib", "ai_edge_litert", "litert", "torch", "optax", "mitsuba"):
    assert mod not in sys.modules, f"Forbidden module imported: {mod}"


def test_pipeline_e2e_vit_large() -> None:
  sample = np.load(GOLDEN / "sample_input.npz", allow_pickle=False)
  glr_g = np.load(GOLDEN / "glr_vit_large.npz", allow_pickle=False)
  gmr_g = np.load(GOLDEN / "gmr_vit_large.npz", allow_pickle=False)
  fit_g = np.load(GOLDEN / "fitter_result.npz", allow_pickle=False)

  image = sample["image"]
  box_center = glr_g["box_center"]
  box_size = glr_g["box_size"]
  cam_full = gmr_g["camera_to_image_full"][0]
  cam_crop = gmr_g["camera_to_image_crop"][0]
  lm_w = fit_g["obs_landmarks_weights"][0, 0, 0]

  pipe = GNMPipeline(root_dir=ROOT, glr_preset="vit_large", accelerator="gpu")
  res = pipe.run(
      image,
      box_center,
      box_size,
      camera_to_image_full=cam_full,
      camera_to_image_crop=cam_crop,
      fitter_steps=800,
      landmark_weights=lm_w,
  )

  assert res.landmarks_2d.shape == (729, 2)
  assert res.landmark_sigmas.shape == (729, 1)
  assert res.fitted_identity.shape == (253,)
  assert res.fitted_expression.shape == (383,)
  assert res.fitted_rotations.shape == (4, 3)
  assert res.fitted_translation.shape == (3,)
  assert res.fitted_vertices.shape == (17821, 3)
  assert res.openxr_blendshapes.shape == (68,)
  assert len(res.openxr_names) == 68
  assert np.all(np.isfinite(res.fitted_vertices))
  assert np.all(np.isfinite(res.openxr_blendshapes))
  assert res.fitted_rmse_px < res.init_rmse_px
  assert res.fitted_rmse_px < 2.5, f"Fitted RMSE {res.fitted_rmse_px:.3f} px >= 2.5 px"

  # Render side-by-side preview PNG (no Mitsuba/LLVM)
  tris = np.asarray(pipe.shape.triangles, dtype=np.int32)
  out_png = render_preview_png(image, res, tris, cam_full, PREVIEW_OUT)
  assert out_png.is_file() and out_png.stat().st_size > 10_000

  print(f"\n[E2E Pipeline (vit_large, 800 steps)] peak_mlx={res.peak_mlx_mb:.1f} MB")
  print(f"  RMSE: init={res.init_rmse_px:.3f} px -> fitted={res.fitted_rmse_px:.3f} px")
  for k, v in res.stage_timings_ms.items():
    print(f"  {k:16s}: {v:.1f} ms")
  print(f"  preview PNG     : {out_png} ({out_png.stat().st_size} bytes)")
