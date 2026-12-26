"""Pure-MLX InferenceBackend conforming to GNM's backend contract.

See `docs/licenses_and_arch_notes.md` Section 4.
Stateless with respect to selected signature (thread-safe across concurrent callers).
"""

from __future__ import annotations

import abc
from collections.abc import Mapping
import dataclasses
import enum
import os
from pathlib import Path
from typing import Self

import mlx.core as mx
import numpy as np

from mlx_gnm.models.tflite_graph_mlx import TFLiteMLXGraph


_TFLITE_STR_TO_NP_DTYPE: dict[str, np.dtype] = {
    "FLOAT32": np.dtype(np.float32),
    "FLOAT16": np.dtype(np.float16),
    "FLOAT64": np.dtype(np.float64),
    "INT32": np.dtype(np.int32),
    "INT64": np.dtype(np.int64),
    "INT16": np.dtype(np.int16),
    "INT8": np.dtype(np.int8),
    "UINT8": np.dtype(np.uint8),
    "UINT32": np.dtype(np.uint32),
    "BOOL": np.dtype(np.bool_),
}


class Accelerator(enum.StrEnum):
  """Supported hardware accelerators for inference backends."""

  CPU = "cpu"
  GPU = "gpu"


def resolve_accelerator(accelerator: Accelerator | str) -> Accelerator:
  normalized = str(accelerator).lower()
  try:
    return Accelerator(normalized)
  except ValueError as exc:
    valid = [member.value for member in Accelerator]
    raise ValueError(
        f"Unsupported accelerator {accelerator!r}. Expected one of: {valid}."
    ) from exc


@dataclasses.dataclass(frozen=True, kw_only=True)
class BackendOptions:
  """Execution options shared across `InferenceBackend` implementations."""

  accelerator: Accelerator | str = Accelerator.GPU
  precision: str = "fp32"
  compile_graph: bool = True

  def __post_init__(self) -> None:
    object.__setattr__(self, "accelerator", resolve_accelerator(self.accelerator))


def resolve_backend_options(
    *,
    accelerator: Accelerator | str | None = None,
    backend_options: BackendOptions | None = None,
) -> BackendOptions | None:
  if accelerator is not None and backend_options is not None:
    raise ValueError("Pass either accelerator or backend_options, not both.")
  if backend_options is not None:
    return backend_options
  if accelerator is not None:
    return BackendOptions(accelerator=resolve_accelerator(accelerator))
  return None


@dataclasses.dataclass(frozen=True, kw_only=True)
class ArraySpec:
  """Tensor specification for model inputs or outputs."""

  shape: tuple[int | None, ...]
  dtype: np.dtype


class InferenceBackend(abc.ABC):
  """Framework-agnostic model execution: NumPy in, NumPy out."""

  @classmethod
  @abc.abstractmethod
  def from_path(
      cls,
      path: os.PathLike[str] | str,
      *,
      options: BackendOptions | None = None,
  ) -> Self: ...

  @abc.abstractmethod
  def __call__(
      self, inputs: Mapping[str, np.ndarray], *, signature: str
  ) -> dict[str, np.ndarray]: ...

  @property
  @abc.abstractmethod
  def signature_names(self) -> tuple[str, ...]: ...

  @abc.abstractmethod
  def get_input_spec(self, *, signature: str) -> Mapping[str, ArraySpec]: ...

  @abc.abstractmethod
  def get_output_spec(self, *, signature: str) -> Mapping[str, ArraySpec]: ...


class MLXBackend(InferenceBackend):
  """Stateless pure-MLX inference backend running converted TFLite graphs on Metal GPU/CPU."""

  def __init__(
      self,
      graph: TFLiteMLXGraph,
      *,
      options: BackendOptions | None = None,
  ) -> None:
    self._graph = graph
    self._options = options if options is not None else BackendOptions(accelerator=Accelerator.GPU)
    self._device = mx.gpu if self._options.accelerator == Accelerator.GPU else mx.cpu

  @classmethod
  def from_path(
      cls,
      path: os.PathLike[str] | str,
      *,
      options: BackendOptions | None = None,
  ) -> Self:
    model_dir = Path(path)
    if not (model_dir / "graph.json").is_file() or not (model_dir / "weights.safetensors").is_file():
      raise FileNotFoundError(
          f"Expected graph.json and weights.safetensors in {model_dir}"
      )
    opts = options if options is not None else BackendOptions(accelerator=Accelerator.GPU)
    device = mx.gpu if opts.accelerator == Accelerator.GPU else mx.cpu
    # CPU fallback runs FP32 for broad kernel support; GPU supports selective fp16_mixed/bf16_mixed.
    precision = opts.precision if opts.accelerator == Accelerator.GPU else "fp32"
    graph = TFLiteMLXGraph(
        model_dir,
        device=device,
        precision=precision,
        compile_graph=opts.compile_graph,
    )
    return cls(graph, options=opts)

  @property
  def model_dir(self) -> Path:
    return self._graph.model_dir

  @property
  def signature_names(self) -> tuple[str, ...]:
    return self._graph.signature_names

  def get_input_spec(self, *, signature: str) -> Mapping[str, ArraySpec]:
    if signature not in self._graph.signatures:
      raise ValueError(
          f"Unknown signature {signature!r}. Available: {self.signature_names}"
      )
    sig = self._graph.signatures[signature]
    return {
        s["name"]: ArraySpec(
            shape=tuple(int(d) if d >= 0 else None for d in s["shape"]),
            dtype=_TFLITE_STR_TO_NP_DTYPE[s["dtype"]],
        )
        for s in sig["inputs"]
    }

  def get_output_spec(self, *, signature: str) -> Mapping[str, ArraySpec]:
    if signature not in self._graph.signatures:
      raise ValueError(
          f"Unknown signature {signature!r}. Available: {self.signature_names}"
      )
    sig = self._graph.signatures[signature]
    return {
        s["name"]: ArraySpec(
            shape=tuple(int(d) if d >= 0 else None for d in s["shape"]),
            dtype=_TFLITE_STR_TO_NP_DTYPE[s["dtype"]],
        )
        for s in sig["outputs"]
    }

  def __call__(
      self, inputs: Mapping[str, np.ndarray], *, signature: str
  ) -> dict[str, np.ndarray]:
    if signature not in self._graph.signatures:
      raise ValueError(
          f"Unknown signature {signature!r}. Available: {self.signature_names}"
      )
    with mx.stream(self._device):
      mx_inputs = {k: mx.array(np.asarray(v)) for k, v in inputs.items()}
      mx_outputs = self._graph.run(mx_inputs, signature=signature)
      mx.eval(*mx_outputs.values())
    return {k: np.asarray(v) for k, v in mx_outputs.items()}
