"""Phase 3 parity & performance tests for ViT-Large MLX models (`glr_vit_large`, `gmr_vit_large`)."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import mlx.core as mx
import numpy as np

from mlx_gnm.models.glr_mlx import GLRMLX
from mlx_gnm.models.gmr_mlx import GMRMLX

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "golden"
GLR_LARGE_DIR = ROOT / "artifacts" / "glr_vit_large"
GMR_LARGE_DIR = ROOT / "artifacts" / "gmr_vit_large"


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
  af = a.reshape(-1).astype(np.float64)
  bf = b.reshape(-1).astype(np.float64)
  denom = np.linalg.norm(af) * np.linalg.norm(bf)
  return float(np.dot(af, bf) / denom) if denom > 0 else 1.0


def test_no_forbidden_imports() -> None:
  for mod in ("tensorflow", "jax", "jaxlib", "ai_edge_litert", "litert"):
    assert mod not in sys.modules, f"Forbidden module imported: {mod}"


def test_glr_vit_large_parity() -> None:
  sample = np.load(GOLDEN / "sample_input.npz", allow_pickle=False)
  golden = np.load(GOLDEN / "glr_vit_large.npz", allow_pickle=False)
  image = sample["image"]
  box_center = golden["box_center"]
  box_size = golden["box_size"]
  ref_coords = golden["image_coordinates"]

  model = GLRMLX.from_path(GLR_LARGE_DIR, accelerator="gpu")
  # Warmup
  _ = model.predict_from_box(image, box_center, box_size)
  mx.reset_peak_memory()
  t0 = time.perf_counter()
  pred_coords, pred_sigmas = model.predict_from_box(image, box_center, box_size)
  dt_ms = (time.perf_counter() - t0) * 1000.0
  peak_mb = mx.get_peak_memory() / (1024 * 1024)

  assert pred_coords.shape == (1, 729, 2)
  assert pred_sigmas.shape == (1, 729, 1)
  assert np.all(np.isfinite(pred_coords))
  assert np.all(np.isfinite(pred_sigmas))

  per_lm_err = np.linalg.norm(pred_coords[0] - ref_coords[0], axis=-1)
  mean_err = float(np.mean(per_lm_err))
  max_err = float(np.max(per_lm_err))
  print(
      f"\n[GLR vit_large] mean_px_err={mean_err:.5f}, max_px_err={max_err:.5f}, "
      f"latency={dt_ms:.1f} ms, peak_mlx={peak_mb:.1f} MB"
  )
  assert mean_err < 0.2, f"GLR vit_large mean pixel error {mean_err} >= 0.2 px"


def test_gmr_vit_large_parity() -> None:
  sample = np.load(GOLDEN / "sample_input.npz", allow_pickle=False)
  glr_golden = np.load(GOLDEN / "glr_vit_large.npz", allow_pickle=False)
  gmr_golden = np.load(GOLDEN / "gmr_vit_large.npz", allow_pickle=False)
  image = sample["image"]
  box_center = glr_golden["box_center"]
  box_size = glr_golden["box_size"]
  cam_crop = gmr_golden["camera_to_image_crop"]

  model = GMRMLX.from_path(GMR_LARGE_DIR, accelerator="gpu")
  assert "inference" in model.signature_names
  assert "inference_with_camera_to_image" in model.signature_names

  # Warmup both signatures
  _ = model.predict_from_box(image, box_center, box_size, camera_to_image_crop=cam_crop)
  mx.reset_peak_memory()
  t0 = time.perf_counter()
  pred = model.predict_from_box(image, box_center, box_size, camera_to_image_crop=cam_crop)
  dt_ms = (time.perf_counter() - t0) * 1000.0
  peak_mb = mx.get_peak_memory() / (1024 * 1024)

  print(f"\n[GMR vit_large (with camera)] latency={dt_ms:.1f} ms, peak_mlx={peak_mb:.1f} MB")
  for key in ("identity", "expression", "rotations", "translation"):
    p = pred[key]
    r = gmr_golden[key]
    assert p.shape == r.shape, f"{key}: {p.shape} != {r.shape}"
    assert np.all(np.isfinite(p)), f"{key} has non-finite values"
    cos = _cosine_sim(p, r)
    mad = float(np.max(np.abs(p - r)))
    print(f"  {key:12s}: cosine={cos:.7f}, max_abs_diff={mad:.3e}")
    assert cos > 0.9999, f"{key} cosine {cos} <= 0.9999"

  # Smoke-test default `inference` signature (without camera_to_image)
  pred_nocam = model.predict_from_box(image, box_center, box_size, camera_to_image_crop=None)
  for key in ("identity", "expression", "rotations", "translation"):
    assert np.all(np.isfinite(pred_nocam[key]))
    assert pred_nocam[key].shape == gmr_golden[key].shape
  print("  [inference (no camera)] OK (all outputs finite & shapes match)")
