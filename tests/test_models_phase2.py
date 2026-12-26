"""Phase 2 parity & contract tests for pure-MLX backend, OpenXR Mapper, and GLR edge_xxs."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import mlx.core as mx
import numpy as np
import pytest

from mlx_gnm.backends import (
    Accelerator,
    ArraySpec,
    BackendOptions,
    InferenceBackend,
    MLXBackend,
)
from mlx_gnm.models.glr_mlx import GLRMLX
from mlx_gnm.models.openxr_mlx import OpenXRMapperMLX

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "golden"
OPENXR_DIR = ROOT / "artifacts" / "openxr_expression_mapper"
GLR_EDGE_DIR = ROOT / "artifacts" / "glr_edge_xxs"


def test_no_forbidden_imports() -> None:
  for mod in ("tensorflow", "jax", "jaxlib", "ai_edge_litert", "litert"):
    assert mod not in sys.modules, f"Forbidden module imported: {mod}"


def test_backend_contract_openxr() -> None:
  backend = MLXBackend.from_path(OPENXR_DIR, options=BackendOptions(accelerator=Accelerator.GPU))
  assert isinstance(backend, InferenceBackend)
  sigs = backend.signature_names
  assert len(sigs) >= 1
  sig = sigs[0]
  in_spec = backend.get_input_spec(signature=sig)
  out_spec = backend.get_output_spec(signature=sig)
  assert all(isinstance(v, ArraySpec) for v in in_spec.values())
  assert all(isinstance(v, ArraySpec) for v in out_spec.values())


def test_openxr_parity() -> None:
  golden = np.load(GOLDEN / "openxr_blendshapes.npz", allow_pickle=False)
  expr = golden["expression_input"]
  ref = golden["openxr_blendshapes"]

  mapper = OpenXRMapperMLX.from_path(OPENXR_DIR, accelerator="gpu")
  assert mapper.output_expression_names is not None
  assert len(mapper.output_expression_names) == 68

  # Warmup
  _ = mapper.pca_to_openxr(expr)
  mx.reset_peak_memory()
  t0 = time.perf_counter()
  pred = mapper.pca_to_openxr(expr)
  dt_ms = (time.perf_counter() - t0) * 1000.0
  peak_mb = mx.get_peak_memory() / (1024 * 1024)

  assert pred.shape == (68,)
  assert np.all(np.isfinite(pred))
  max_diff = float(np.max(np.abs(pred - ref)))
  mean_diff = float(np.mean(np.abs(pred - ref)))
  print(f"\n[OpenXR] max_abs_diff={max_diff:.3e}, mean_abs_diff={mean_diff:.3e}, latency={dt_ms:.2f} ms, peak_mlx={peak_mb:.2f} MB")
  assert max_diff < 1e-4, f"OpenXR max_abs_diff {max_diff} >= 1e-4"


def test_glr_edge_xxs_parity() -> None:
  sample = np.load(GOLDEN / "sample_input.npz", allow_pickle=False)
  golden = np.load(GOLDEN / "glr_edge_xxs.npz", allow_pickle=False)
  image = sample["image"]
  box_center = golden["box_center"]
  box_size = golden["box_size"]
  ref_coords = golden["image_coordinates"]  # (1, 729, 2)

  model = GLRMLX.from_path(GLR_EDGE_DIR, accelerator="gpu")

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
  print(f"\n[GLR edge_xxs] mean_px_err={mean_err:.5f}, max_px_err={max_err:.5f}, latency={dt_ms:.2f} ms, peak_mlx={peak_mb:.2f} MB")
  assert mean_err < 0.2, f"GLR edge_xxs mean pixel error {mean_err} >= 0.2 px"
