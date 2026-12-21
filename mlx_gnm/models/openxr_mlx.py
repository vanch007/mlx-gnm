"""Pure-MLX OpenXR Expression Mapper wrapper."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Self

import numpy as np
import numpy.typing as npt

from mlx_gnm.backends.mlx_backend import Accelerator, BackendOptions, MLXBackend


class OpenXRMapperMLX:
  """Maps 383-D GNM v4 PCA expression parameters to 68 OpenXR blendshapes."""

  def __init__(self, backend: MLXBackend) -> None:
    self._backend = backend
    self._signature = backend.signature_names[0]
    self._input_name = next(iter(backend.get_input_spec(signature=self._signature).keys()))
    self._output_name = next(iter(backend.get_output_spec(signature=self._signature).keys()))
    meta_path = backend.model_dir / "metadata.json"
    self._metadata: dict | None = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else None
    )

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
  def output_expression_names(self) -> tuple[str, ...] | None:
    if self._metadata is None:
      return None
    names = self._metadata.get("output_expression_names")
    return tuple(names) if names is not None else None

  def pca_to_openxr(self, expression: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """Convert PCA expression array of shape `(..., 383)` to `(..., 68)`."""
    arr = np.asarray(expression, dtype=np.float32)
    if arr.ndim < 1 or arr.shape[-1] != 383:
      raise ValueError(f"Expected shape (..., 383), got {arr.shape}")
    lead_shape = arr.shape[:-1]
    flat = arr.reshape(-1, 383)
    outs = []
    # Model is compiled with static batch=1; run per-sample cleanly.
    for i in range(flat.shape[0]):
      out_dict = self._backend(
          {self._input_name: flat[i : i + 1]},
          signature=self._signature,
      )
      outs.append(out_dict[self._output_name][0])
    result = np.stack(outs, axis=0).astype(np.float32)
    return result.reshape((*lead_shape, result.shape[-1]))

  def __call__(self, expression: npt.ArrayLike) -> npt.NDArray[np.float32]:
    return self.pca_to_openxr(expression)
