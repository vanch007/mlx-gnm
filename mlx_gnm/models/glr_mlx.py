"""Pure-MLX GNM Landmarks Regressor (GLR) wrapper for edge_xxs and vit_large."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Self

import cv2
import numpy as np

from mlx_gnm.backends.mlx_backend import Accelerator, BackendOptions, MLXBackend


def compute_roi_from_box(
    box_center: np.ndarray,
    box_size: np.ndarray,
    roi_size: tuple[int, int] = (448, 448),
    expansion_factor: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
  """Match upstream ROI.from_box (FIT_ASPECT_RATIO + expansion_factor).

  Returns `(src_top_left (2,), src_size (2,))`.
  """
  cx, cy = float(box_center[0]), float(box_center[1])
  bw, bh = float(box_size[0]), float(box_size[1])
  dst_w, dst_h = float(roi_size[0]), float(roi_size[1])
  dst_aspect = dst_w / dst_h
  src_aspect = bw / bh if bh > 0 else 1.0
  if src_aspect > dst_aspect:
    src_w = bw
    src_h = bw / dst_aspect
  else:
    src_h = bh
    src_w = bh * dst_aspect
  scale = 1.0 + expansion_factor
  src_w *= scale
  src_h *= scale
  top_left = np.array([cx - 0.5 * src_w, cy - 0.5 * src_h], dtype=np.float64)
  size = np.array([src_w, src_h], dtype=np.float64)
  return top_left, size


def extract_roi_image(
    image: np.ndarray,
    src_top_left: np.ndarray,
    src_size: np.ndarray,
    dst_size: tuple[int, int] = (448, 448),
    border_mode: int = cv2.BORDER_CONSTANT,
) -> tuple[np.ndarray, np.ndarray]:
  """Extract ROI crop using OpenCV affine warp matching GNM's ROI.extract_image.

  Returns `(crop_uint8 (H, W, 3), source_to_roi_2x3)`.
  """
  dst_w, dst_h = int(dst_size[0]), int(dst_size[1])
  sx = dst_w / float(src_size[0])
  sy = dst_h / float(src_size[1])
  tx = -float(src_top_left[0]) * sx
  ty = -float(src_top_left[1]) * sy
  transform = np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float64)
  roi_scale = 0.5 * (sx + sy)
  prescale = roi_scale * 2.0
  if prescale < 1.0:
    src_resized = cv2.resize(
        image, None, fx=prescale, fy=prescale, interpolation=cv2.INTER_AREA
    )
    transform_adj = transform @ np.diag([1.0 / prescale, 1.0 / prescale, 1.0])
  else:
    src_resized = image
    transform_adj = transform
  crop = cv2.warpAffine(
      src_resized,
      transform_adj,
      (dst_w, dst_h),
      flags=cv2.INTER_LINEAR,
      borderMode=border_mode,
  )
  return np.asarray(crop, dtype=np.uint8), transform


class GLRMLX:
  """Pure-MLX wrapper around GLR (`edge_xxs` or `vit_large`) backend."""

  def __init__(self, backend: MLXBackend) -> None:
    self._backend = backend
    meta_path = backend.model_dir / "metadata.json"
    self._metadata: dict = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    )
    self._signature: str = self._metadata.get("default_signature", backend.signature_names[0])
    roi_info = self._metadata.get("roi_info", {})
    sz = roi_info.get("roi_size", {"width": 448, "height": 448})
    self.roi_size: tuple[int, int] = (int(sz["width"]), int(sz["height"]))
    self.expansion_factor: float = float(roi_info.get("expansion_factor", 0.2))
    pad_str = str(roi_info.get("padding_mode", "constant")).strip().lower()
    self.border_mode: int = {
        "constant": cv2.BORDER_CONSTANT,
        "replicate": cv2.BORDER_REPLICATE,
        "reflect": cv2.BORDER_REFLECT,
        "": cv2.BORDER_REPLICATE,
    }.get(pad_str, cv2.BORDER_CONSTANT)

  @classmethod
  def from_path(
      cls,
      model_dir: os.PathLike[str] | str,
      *,
      accelerator: Accelerator | str = Accelerator.GPU,
      precision: str | None = None,
      compile_graph: bool = True,
  ) -> Self:
    # Default GLR vit_large to selective fp16_mixed on GPU (-50% weight RAM: 1587 -> 795 MB,
    # 0.0197 px mean error vs 0.2 px threshold) while keeping tiny glr_edge_xxs in fast fp32 (8.25 ms).
    if precision is None:
      is_large = "vit_large" in Path(model_dir).name.lower()
      eff_precision = "fp16_mixed" if (is_large and str(accelerator).lower() == "gpu") else "fp32"
    else:
      eff_precision = precision
    backend = MLXBackend.from_path(
        model_dir,
        options=BackendOptions(
            accelerator=accelerator,
            precision=eff_precision,
            compile_graph=compile_graph,
        ),
    )
    return cls(backend)

  def predict_crop(self, crop_uint8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run GLR directly on a `(H, W, 3)` or `(B, H, W, 3)` uint8 ROI crop.

    Returns `(landmarks_pixel (B, 729, 2), sigmas (B, 729, 1))`.
    """
    arr = np.asarray(crop_uint8, dtype=np.uint8)
    if arr.ndim == 3:
      arr = arr[np.newaxis, ...]
    out = self._backend({"image": arr}, signature=self._signature)
    coords = np.asarray(out["landmarks_pixel"], dtype=np.float32)
    variances = np.asarray(out["landmarks_variances"], dtype=np.float32)
    sigmas = np.sqrt(np.maximum(variances, 0.0)).astype(np.float32)
    return coords, sigmas

  def predict_from_box(
      self,
      image: np.ndarray,
      box_center: np.ndarray,
      box_size: np.ndarray,
  ) -> tuple[np.ndarray, np.ndarray]:
    """Crop ROI from `image` using `box_center`/`box_size` and return full-image landmarks.

    Returns `(image_coordinates (1, 729, 2), image_sigmas (1, 729, 1))`.
    """
    src_tl, src_sz = compute_roi_from_box(
        box_center,
        box_size,
        roi_size=self.roi_size,
        expansion_factor=self.expansion_factor,
    )
    crop, _ = extract_roi_image(
        image,
        src_tl,
        src_sz,
        dst_size=self.roi_size,
        border_mode=self.border_mode,
    )
    roi_coords, roi_sigmas = self.predict_crop(crop)
    # Map ROI pixel coordinates back to source image pixel coordinates
    sx = float(src_sz[0]) / float(self.roi_size[0])
    sy = float(src_sz[1]) / float(self.roi_size[1])
    img_coords = roi_coords.copy()
    img_coords[..., 0] = img_coords[..., 0] * sx + float(src_tl[0])
    img_coords[..., 1] = img_coords[..., 1] * sy + float(src_tl[1])
    roi_scale = 0.5 * (1.0 / sx + 1.0 / sy)
    img_sigmas = roi_sigmas / roi_scale
    return img_coords.astype(np.float32), img_sigmas.astype(np.float32)
