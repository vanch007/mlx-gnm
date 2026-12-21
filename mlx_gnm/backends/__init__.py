"""Pure-MLX inference backends conforming to GNM's InferenceBackend interface."""

from mlx_gnm.backends.mlx_backend import (
    Accelerator,
    ArraySpec,
    BackendOptions,
    InferenceBackend,
    MLXBackend,
    resolve_backend_options,
)

__all__ = [
    "Accelerator",
    "ArraySpec",
    "BackendOptions",
    "InferenceBackend",
    "MLXBackend",
    "resolve_backend_options",
]
