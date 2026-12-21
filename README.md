# mlx-gnm

Pure-MLX port of Google's [GNM](https://github.com/google/GNM) (v4.0 `HEAD`) parametric head model, inference models, first-order anatomical fitter, and OpenXR expression mapper — running natively on Apple Silicon Metal GPU with **zero** runtime dependency on JAX, TensorFlow, PyTorch, LiteRT, Optax, or Mitsuba.

![mlx-gnm preview](benchmarks/preview_mlx_gnm.png)

## Architecture

```
sample portrait
  ├─► GLRMLX (edge_xxs or vit_large) ──► 729 2D landmarks + sigmas
  ├─► GMRMLX (vit_large)             ──► initial identity (253), expression (383), rotations (4×3), translation (3)
  ├─► GNMShapeMLX (gnm_head.npz)     ──► posed mesh (17,821 × 3), joints, normals, sparse/dense landmarks
  ├─► MLXFitter (12 loss terms)      ──► refined params via mx.value_and_grad + Adam (warmup-cosine LR)
  └─► OpenXRMapperMLX                ──► 68 OpenXR XR_ANDROID_face_tracking blendshapes
```

| Package Path | Purpose |
| :--- | :--- |
| `mlx_gnm/shape/gnm_mlx.py` | Pure-MLX `GNMShapeMLX` (identity/expression GEMM bases, pose correctives, optional `DeformationRigMLX`, `BONE_ALIGNED <-> WORLD_ALIGNED`, sparse/dense landmarks, normals) |
| `mlx_gnm/fitter/` | Pure-MLX `losses.py` (12 canonical `build_face_loss` single-image terms) & `MLXFitter` (`mx.compile`, warmup-cosine Adam) |
| `mlx_gnm/backends/mlx_backend.py` | Stateless `MLXBackend` matching upstream `InferenceBackend` contract |
| `mlx_gnm/models/` | Pure-MLX TFLite graph executor (`tflite_graph_mlx.py`), `OpenXRMapperMLX`, `GLRMLX`, `GMRMLX` |
| `mlx_gnm/pipeline.py` | End-to-end `GNMPipeline` + lightweight OpenCV preview renderer (`render_preview_png`) |
| `tools/convert_tflite_to_mlx.py` | Local `.tflite` → `weights.safetensors` + `graph.json` converter (supports inline & external `Buffer.Offset/Size` mmap buffers) |
| `benchmarks/bench_vs_ref.py` | Reproducible MLX Metal GPU vs LiteRT/JAX/NumPy CPU benchmark suite |

## Quickstart

```bash
# Install editable package inside the MLX virtualenv (mlx >= 0.33, numpy, scipy, opencv-python)
.venv-mlx/bin/python -m pip install -e . --no-deps

# Run all verification tests (no PYTHONPATH needed)
.venv-mlx/bin/pytest -v tests/test_shape_mlx.py tests/test_fitter_mlx.py tests/test_models_phase2.py tests/test_models_phase3.py tests/test_pipeline_e2e.py

# Re-run the M3 Max head-to-head benchmark (writes benchmarks/results_m3max.json)
.venv-mlx/bin/python benchmarks/bench_vs_ref.py
```

## Converting `.tflite` Models Locally

Multi-GB weights are **not** committed to Git. Run `tools/convert_tflite_to_mlx.py` inside `.venv-ref` against your locally cached official Apache-2.0 `.tflite` files:

```bash
.venv-ref/bin/python tools/convert_tflite_to_mlx.py \
  --tflite /path/to/model.tflite \
  --out-dir artifacts/<model_name> \
  --name <model_name>
```

Expected local artifacts under `artifacts/`:
- `openxr_expression_mapper/` (`2.56 MB` safetensors, 44 tensors)
- `glr_edge_xxs/` (`31.75 MB` safetensors, 320 tensors)
- `glr_vit_large/` (`1,513.95 MB` safetensors, 655 tensors)
- `gmr_vit_large/` (`1,785.38 MB` safetensors, 731 tensors, 2 signatures: `inference`, `inference_with_camera_to_image`)

## Benchmark Results (Apple M3 Max, 128 GB, macOS 27.4, MLX 0.33.0, FP32)

All numbers below are measured by `benchmarks/bench_vs_ref.py` and saved verbatim in [`benchmarks/results_m3max.json`](benchmarks/results_m3max.json). Latencies are medians after warmup.

| Stage | MLX Metal GPU | Reference (CPU) | Speedup | Peak MLX RAM | Parity vs Golden / Ref |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `openxr_expression_mapper` | `0.749 ms` | `0.035 ms` (LiteRT) | `0.05×` | `2.6 MB` | `max_abs_diff = 2.980e-07` |
| `glr_edge_xxs` | `8.198 ms` | `121.167 ms` (LiteRT) | **`14.8×`** | `330.0 MB` | `mean_px_err = 0.00226 px` (max `0.026 px`) |
| `glr_vit_large` | `152.709 ms` | `10,813.609 ms` (LiteRT) | **`70.8×`** | `3,148.5 MB` | `mean_px_err = 0.00011 px` (max `0.00083 px`) |
| `gmr_vit_large` | `46.556 ms` | `2,726.932 ms` (LiteRT) | **`58.6×`** | `2,264.3 MB` | `cosine = 1.0000000` (all 4 outputs) |
| `GNMShapeMLX` (`bs=1`, compiled) | `0.835 ms` | `2.361 ms` (NumPy) / `1.810 ms` (JAX jit) | **`2.83×` / `2.17×`** | `198.1 MB` | `1.19e-7` vertices, `0.0` joints (16 random vs `gnm_jax`) |
| `GNMShapeMLX` (`bs=16`, compiled) | `1.939 ms` | `7.207 ms` (NumPy) / `4.642 ms` (JAX jit) | **`3.72×` / `2.39×`** | `198.1 MB` | `< 1e-5` (incl. `BONE_ALIGNED` & `deformation_rig`) |
| `MLXFitter` (400 steps, single image) | `3.620 s` (`9.05 ms/step`) | 2,000-step JAX CPU golden | — | `161.4 MB` | RMSE `10.654 px → 1.697 px` (golden 2,000-step: `0.907 px`) |

> End-to-end `GNMPipeline` (Phase 4A, `glr_vit_large` → `gmr_vit_large` → `GNMShapeMLX` → 800-step `MLXFitter` → `OpenXRMapperMLX`): **~3.48 GB** peak MLX memory, RMSE `22.111 px → 2.083 px`.

## Apple Silicon Unified Memory Tier Guidance

| Mac Unified RAM | Recommended Configuration |
| :--- | :--- |
| **16 GB** | `glr_edge_xxs` + `gmr_vit_large` (sequentially loaded) + `GNMShapeMLX` + `MLXFitter` + `OpenXRMapperMLX` (avoid keeping both ViT-Large models resident simultaneously) |
| **24 GB** | Full single-image pipeline including `glr_vit_large` (~3.5 GB peak MLX RAM with `mx.clear_cache()` between stages) |
| **32 GB** | Full pipeline with both ViT-Large models warm in memory and moderate batching |
| **48–64 GB** | Comfortable headroom for batched `GNMShapeMLX`, multi-image fitting, and concurrent dev tools |
| **128 GB+** | Full FP32 pipeline + large batched sweeps / video frame chunks with ample headroom |

## Caveats & Notes

- **Fitter step count:** The benchmark compares **400 steps** of `MLXFitter` on Metal GPU (`3.62 s`, `1.697 px` RMSE) against the upstream golden **2,000-step** JAX CPU reference (`0.907 px` RMSE). Increasing `num_steps` in `single_image_preset` tightens RMSE further at linear step cost (`~9 ms/step`).
- **OpenXR Mapper latency:** Because `openxr_expression_mapper` is a tiny 2.6 MB MLP, LiteRT CPU (`0.035 ms`) beats Metal GPU dispatch overhead (`0.749 ms`). It stays on MLX in the default pipeline for simplicity and zero extra runtime dependency.
- **Precision:** Default weights and compute are **FP32**. An in-memory FP16 cast check on `gmr_vit_large` ran cleanly with finite outputs, but FP32 remains the default for parity.
- **No Mitsuba / LLVM dependency:** Preview renders use a lightweight OpenCV painter-sorted renderer (`render_preview_png`).
- **Out-of-scope uses:** Per the `google/gnm-expression-mapper-v4` model card, these models are not intended for biometric identification or medical diagnostics.

## License & Attribution

Code in `mlx-gnm` is licensed under the **Apache License 2.0**.

Portions of the parametric shape math, loss definitions, and model architecture are adapted from **Google LLC**'s Apache-2.0 licensed repositories:
- [`google/GNM`](https://github.com/google/GNM) (code, Apache-2.0)
- [`google/gnm-v4`](https://huggingface.co/google/gnm-v4) (`gnm_head.npz`, Apache-2.0)
- [`google/gnm-expression-mapper-v4`](https://huggingface.co/google/gnm-expression-mapper-v4) (TFLite MLP, Apache-2.0)

Converted `.safetensors` / `graph.json` artifacts produced by `tools/convert_tflite_to_mlx.py` are reformatted derivatives of those Apache-2.0 weights and retain full Google LLC copyright and attribution notices.

## Author

- **X (Twitter)**: [@vanchYe](https://x.com/vanchYe) — Mac Local AI / Apple Silicon MLX benchmarks & ports
- **GitHub**: [vanch007](https://github.com/vanch007)
