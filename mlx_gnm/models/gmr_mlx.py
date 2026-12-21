"""Pure-MLX GNM Mesh Regressor (GMR) wrapper for `gmr_vit_large`."""

from __future__ import annotations

import json
import os
from typing import Self

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from mlx_gnm.backends.mlx_backend import Accelerator, BackendOptions, MLXBackend
from mlx_gnm.models.glr_mlx import compute_roi_from_box, extract_roi_image


def rotmats_to_axis_angle(rotmats: np.ndarray) -> np.ndarray:
  """Convert rotation matrices `(..., 3, 3)` to axis-angle `(..., 3)` float32."""
  orig_shape = rotmats.shape[:-2]
  flat = np.asarray(rotmats, dtype=np.float64).reshape(-1, 3, 3)
  rotvecs = Rotation.from_matrix(flat).as_rotvec()
  return rotvecs.reshape((*orig_shape, 3)).astype(np.float32)


class GMRMLX:
  """Pure-MLX wrapper around GMR (`gmr_vit_large`) backend."""

  def __init__(self, backend: MLXBackend) -> None:
    self._backend = backend
    meta_path = backend.model_dir / "metadata.json"
    self._metadata: dict = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    )
    roi_info = self._metadata.get("roi_info", {})
    sz = roi_info.get("roi_size", {"width": 252, "height": 252})
    self.roi_size: tuple[int, int] = (int(sz["width"]), int(sz["height"]))
    self.expansion_factor: float = float(roi_info.get("expansion_factor", 0.2))
    pad_str = str(roi_info.get("padding_mode", "replicate")).strip().lower()
    self.border_mode: int = {
        "constant": cv2.BORDER_CONSTANT,
        "replicate": cv2.BORDER_REPLICATE,
        "reflect": cv2.BORDER_REFLECT,
        "": cv2.BORDER_REPLICATE,
    }.get(pad_str, cv2.BORDER_REPLICATE)

  @classmethod
  def from_path(
      cls,
      model_dir: os.PathLike[str] | str,
      *,
      accelerator: Accelerator | str = Accelerator.GPU,
  ) -> Self:
    backend = MLXBackend.from_path(
        model_dir,
        options=BackendOptions(accelerator=accelerator),
    )
    return cls(backend)

  @property
  def signature_names(self) -> tuple[str, ...]:
    return self._backend.signature_names

  def predict_crop(
      self,
      crop_uint8: np.ndarray,
      *,
      camera_to_image: np.ndarray | None = None,
  ) -> dict[str, np.ndarray]:
    """Run GMR on `(H, W, 3)` or `(B, H, W, 3)` uint8 ROI crop.

    If `camera_to_image` `(3, 3)` or `(B, 3, 3)` is supplied, uses signature
    `inference_with_camera_to_image`; otherwise uses `inference`.

    Returns dict with keys:
      - `identity`: `(B, 253)` float32
      - `expression`: `(B, 383)` float32
      - `rotations`: `(B, 4, 3)` float32 (axis-angle)
      - `rotmats`: `(B, 4, 3, 3)` float32
      - `translation`: `(B, 3)` float32
    """
    arr = np.asarray(crop_uint8, dtype=np.uint8)
    if arr.ndim == 3:
      arr = arr[np.newaxis, ...]
    if camera_to_image is not None:
      cam = np.asarray(camera_to_image, dtype=np.float32)
      if cam.ndim == 2:
        cam = cam[np.newaxis, ...]
      raw = self._backend(
          {"color_image": arr, "camera_to_image": cam},
          signature="inference_with_camera_to_image",
      )
    else:
      raw = self._backend(
          {"color_image": arr},
          signature="inference",
      )
    rotmats = np.asarray(raw["rotations.rotmats"], dtype=np.float32)
    b = arr.shape[0]
    return {
        "identity": np.asarray(raw["identity.coefficients"], dtype=np.float32).reshape(b, 253),
        "expression": np.asarray(raw["expression.coefficients"], dtype=np.float32).reshape(b, 383),
        "rotmats": rotmats.reshape(b, 4, 3, 3),
        "rotations": rotmats_to_axis_angle(rotmats.reshape(b, 4, 3, 3)),
        "translation": np.asarray(raw["translation.camera"], dtype=np.float32).reshape(b, 3),
    }

  def predict_from_box(
      self,
      image: np.ndarray,
      box_center: np.ndarray,
      box_size: np.ndarray,
      *,
      camera_to_image_crop: np.ndarray | None = None,
  ) -> dict[str, np.ndarray]:
    """Crop ROI from `image` using `box_center`/`box_size` and predict GNM params."""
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
    return self.predict_crop(crop, camera_to_image=camera_to_image_crop)
