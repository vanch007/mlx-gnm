# mlx-gnm — Pure-MLX GNM Ecosystem (Head + Body + 3D Mocap)

Pure-MLX Apple Silicon ecosystem for Google's [GNM](https://github.com/google/GNM) covering:
- **`GNM Head` (`v4.0`, 17,821 verts)** + full **`GNM Head Prediction`** (`GLR edge_xxs/vit_large`, `GMR vit_large`, 12-term `MLXFitter`, `OpenXR` 68-blendshape mapper)
- **`GNM Body (Preview)` (`v4.0`, 37,105 verts / 37,000 quads)** with `88`-joint swing-twist `DeformationRigMLX` (`64` control + `24` twist helpers) and the **`61`-dim analytical bone-scale space** (`skeletal_pca_mapping`)
- **Semantic Samplers** (`ExpressionSampler` & `IdentitySampler`, pure-NumPy CVAE decoders)
- **Studio-Grade 3D Full-Body + Hands + Face Motion Capture (`mlx_gnm.mocap`)**: cross-topology 1-to-1 dense barycentric retargeting from `MHR` (`SAM 3D Body`) + `GMR` facial expressions + **V2.2 unified `SO(3)` DCT solver** (`vision_hand_cropper.swift` true-square 42-joint Apple Vision hands) into a compact **5-layer decoupled `GNM Body` motion asset (`motion_gnm_body.npz`)** with **live post-editing (zero re-fitting)**, **3-view Live Studio** (synced audio MP4 recorder, Dark/EN UI), **universal textured GLB/VRM driver**, **bidirectional [Humanoit](https://github.com/azakhary/humanoit) bridge**, and headless **Blender Cycles Metal GPU** rendering.

Zero runtime dependency on JAX, TensorFlow, PyTorch, LiteRT, Optax, or Mitsuba.

![mlx-gnm preview](benchmarks/preview_mlx_gnm.png)

## Ecosystem Architecture

```
GNM Head Pipeline (single image / portrait)
  ├─► GLRMLX (edge_xxs or vit_large) ──► 729 2D landmarks + sigmas
  ├─► GMRMLX (vit_large)             ──► identity (253), expression (383), pose (4×3), translation (3)
  ├─► GNMShapeMLX (gnm_head.npz)     ──► posed mesh (17,821 × 3), joints, normals, landmarks
  ├─► MLXFitter (12 loss terms)      ──► refined params via mx.value_and_grad + Adam
  └─► OpenXRMapperMLX                ──► 68 OpenXR XR_ANDROID_face_tracking blendshapes

GNM Body 3D Mocap & Live 5-Layer Post-Editing Pipeline (video -> editable 3D rig)
  ├─► Stage 1 (3D Sensor)            ──► SAM 3D Body (MHR 18,439 verts, via mlx-mannequin) + GMR (383-dim face)
  ├─► Stage 2 (1-to-1 Transfer)      ──► Precomputed Voronoi barycentric map (30,584 skin verts, 3.48 mm rest median)
  ├─► Stage 3 (Pure-MLX Fitter)      ──► Stage A: 5-keyframe 352-dim identity lock (61 bone scales + 291 surface)
  │                                      Stage B: mx.compile 64-joint swing-twist tracking + hinge/spine priors
  │                                      Stage C: Zero-phase 1-Euro smoothing (body smooth, hands crisp)
  ├─► Stage 4 (5-Layer Asset)        ──► GNMBodyMotionAsset (.npz, ~0.88 MB / 448 frames)
  │                                      Live edits: 61-dim bones | 291-dim surface | 383-dim expr (zero re-fitting)
  └─► Stage 5 (Studio Render)        ──► Headless Blender Cycles Metal GPU (37K quads + SUBSURF L1)
                                         Outputs: Clay MP4, Compare MP4, 9-Angle QA, ControlNet Normal & Depth
```

## Package Map

| Package Path | Purpose |
| :--- | :--- |
| `mlx_gnm/shape/gnm_mlx.py` | Pure-MLX `GNMShapeMLX` (Head & Body, `DeformationRigMLX` 88-joint swing-twist, `61`-dim `edit_bone_scales` / `sample_skeletal_identity` / `bone_scale_std` / `identity_region_slices`) |
| `mlx_gnm/shape/semantic_sampler.py` | Pure-NumPy CVAE `ExpressionSampler` (20 classes + blending) & `IdentitySampler` (`Gender` × `Ethnicity`) |
| `mlx_gnm/fitter/` | Pure-MLX `losses.py` (12 single-image face loss terms) & `MLXFitter` (`mx.compile`, warmup-cosine Adam) |
| `mlx_gnm/models/` | Pure-MLX TFLite graph executor (`tflite_graph_mlx.py`), `OpenXRMapperMLX`, `GLRMLX`, `GMRMLX` |
| `mlx_gnm/backends/mlx_backend.py` | Stateless `MLXBackend` matching upstream `InferenceBackend` contract |
| `mlx_gnm/pipeline.py` | End-to-end `GNMPipeline` + lightweight OpenCV preview renderer (`render_preview_png`) |
| `mlx_gnm/mocap/correspondence.py` | Cross-topology `MHR (18,439)` ↔ `GNM Body (30,584 exterior skin)` Voronoi barycentric mapper |
| `mlx_gnm/mocap/retarget.py` | Pure-MLX dense 3D parametric fitter (`fit_mhr_sequence_to_gnm_body`) + `zero_phase_one_euro` |
| `mlx_gnm/mocap/unified_solver.py` + `so3_mlx.py` + `hand_refiner.py` | V2.2 unified whole-body `SO(3)` + DCT temporal solver with `vision_hand_cropper.swift` true-square 42-joint Apple Vision hand tracking |
| `mlx_gnm/mocap/fast_sam3d_mlx.py` + `fast_mhr_mlx.py` | `5×` pure-MLX Stage 1 SAM 3D Body engine (fused FP16 DINOv3-H+ backbone, compiled mini-batch decoder, BFS depth-batched FK) |
| `mlx_gnm/mocap/face_fusion.py` | Pure-MLX `GNM Head` → `GNM Body` real facial identity (`183` dims), `383`-dim expressions & binocular eye gaze fusion |
| `mlx_gnm/mocap/foot_contact.py` | Pure-MLX anti-foot-skate ground contact locking (`-61.8%` horizontal skate, `0.0 mm` floor penetration, `0.0` upper-body drift) |
| `mlx_gnm/mocap/exporters.py` | Industry-standard rigged/animated `.bvh`, skinned glTF 2.0 `.glb`, and Blender/UE5/Maya Binary `.fbx` exporters (bakes live 61-dim bone scales) |
| `mlx_gnm/mocap/web_studio.py` + `studio_routes.py` + `studio_ui.html` | Interactive **3-View Live Studio** (`mlx-gnm-studio`, port `8788`: Source Video / Source Cam + Overlay / 360° Free Orbit, synced stereo MP4 recorder, Dark/EN UI, 1-click GLB/FBX/BVH export) |
| `mlx_gnm/mocap/external_avatars.py` + `static/glb_driver.js` + `static/humanoit_shaders.js` + `static/skin_lookdev.js` + `avatar_library.py` | Universal textured **GLB/VRM driver** (`65`-bone twist & necktie/coat-hem spring physics, `51`-ARKit morphs), real-time **Humanoit-grade WebGL lookdev** (d'Eon 6-Gaussian SSS LUT, dual-lobe GGX, micro-pores, optical cornea parallax/caustic, Kajiya-Kay hair sheen, dynamic Smile/Frown wrinkle maps) & 1-photo parametric avatar creator |
| `mlx_gnm/mocap/humanoit_bridge.py` | Bidirectional `mlx-gnm` ↔ [Humanoit](https://github.com/azakhary/humanoit) bridge: 64-joint body mapping, `OpenXR-68 → ARKit-51 → Humanoit 251 rawControls`, `Body GLB + Face CSV` export & zero-restart `humanoit_drop/` hot-scan |
| `mlx_gnm/mocap/editor.py` | 5-layer decoupled `GNMBodyMotionAsset` (save/load, `with_bone_scales`, `with_surface_edit`, `with_expression_edit`) |
| `mlx_gnm/mocap/blender_render.py` | Headless Blender Cycles Metal GPU orchestrator (9-angle QA, compare MP4, post-edit showcase, ControlNet normal/depth) |
| `mlx_gnm/mocap/cli.py` | Unified `mlx-gnm-mocap` CLI (`tools/gnm_mocap.py`) |
| `tools/convert_tflite_to_mlx.py` | Local `.tflite` → `weights.safetensors` + `graph.json` converter |
| `tools/build_mhr_gnm_correspondence.py` | One-time builder for `artifacts/mhr_to_gnm_correspondence.npz` |

## Quickstart

```bash
# Install editable package inside the MLX virtualenv
uv pip install --python .venv-mlx/bin/python --no-deps -e .

# Run full verification suite (Head + Body + Semantic Samplers + Mocap Ecosystem)
.venv-mlx/bin/pytest -v tests

# 1. Fit cached MHR 3D meshes + GMR expressions -> 5-layer GNM Body asset + 9-angle QA + compare MP4
.venv-mlx/bin/mlx-gnm-mocap \
  --mhr-npz /path/to/meshes.npz \
  --gmr-npz /path/to/gmr_head_pose.npz \
  --video /path/to/input.mp4 \
  --out-dir outputs/demo \
  --samples 10 --control-passes --post-edit-showcase

# 2. Live 5-layer post-editing on an existing motion asset (ZERO re-fitting!)
.venv-mlx/bin/mlx-gnm-mocap \
  --asset outputs/demo/motion_gnm_body.npz \
  --edit-bones "legs=+0.20,spine=+0.08,shoulders=-0.12" \
  --semantic-expr "HAPPY:0.7,SMILE_WIDE:0.3" \
  --out-dir outputs/demo_tall_smile --qa-only
# 3. Launch live 360° interactive Skeleton Scale Space 3D Dance Studio (with live bone sliders & 1-click GLB/FBX/BVH export)
.venv-mlx/bin/mlx-gnm-studio --asset outputs/gnm_ecosystem_demo/motion_gnm_body.npz --port 8788

# 4. Headless CLI with GNM Face Fusion + Foot Contact Lock + GLB/FBX/BVH export
.venv-mlx/bin/mlx-gnm-mocap \
  --asset outputs/gnm_ecosystem_demo/motion_gnm_body.npz \
  --fuse-gnm-face --foot-lock --export-glb --export-fbx --export-bvh --no-render \
  --out-dir outputs/demo_exports
```

### Python API — 61-Dim Analytical Bone-Scale Space & Live Post-Editing

```python
from mlx_gnm.shape import ExpressionSampler, GNMShapeMLX, JointRotationFrame
from mlx_gnm.mocap import GNMBodyMotionAsset

body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
asset = GNMBodyMotionAsset.load("outputs/gnm_ecosystem_demo/motion_gnm_body.npz")

# Edit analytical per-bone axial lengths (+18 cm taller) while keeping identical motion!
taller = asset.with_bone_scales(body, {"legs": +0.20, "spine": +0.08, "shoulders": -0.12})

# Edit facial expression via CVAE semantic sampler without touching body pose or skeleton
smile = ExpressionSampler().blend({"HAPPY": 0.7, "SMILE_WIDE": 0.3})[0]
smiling = taller.with_expression_edit(scale=1.35, additive=0.55 * smile)
verts = smiling.evaluate_vertices(body=body)  # (T, 37105, 3) on Metal GPU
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
- `gmr_vit_large/` (`1,785.38 MB` safetensors, 731 tensors)
- `mhr_to_gnm_correspondence.npz` (`0.58 MB`, built once via `tools/build_mhr_gnm_correspondence.py`)

## Verified Benchmarks & Accuracy (Apple M3 Max, 128 GB, MLX 0.33.0, FP32)

### 1. GNM Head & Body Core Primitives (`benchmarks/results_m3max.json`)

| Stage | MLX Metal GPU | Reference (CPU) | Speedup | Peak MLX RAM | Parity vs Golden / Ref |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `openxr_expression_mapper` | `0.749 ms` | `0.035 ms` (LiteRT) | `0.05×` | `2.6 MB` | `max_abs_diff = 2.980e-07` |
| `glr_edge_xxs` | `8.198 ms` | `121.167 ms` (LiteRT) | **`14.8×`** | `330.0 MB` | `mean_px_err = 0.00226 px` |
| `glr_vit_large` | `152.709 ms` | `10,813.609 ms` (LiteRT) | **`70.8×`** | `3,148.5 MB` | `mean_px_err = 0.00011 px` |
| `gmr_vit_large` | `46.556 ms` | `2,726.932 ms` (LiteRT) | **`58.6×`** | `2,264.3 MB` | `cosine = 1.0000000` |
| `GNMShapeMLX Head` (`bs=1` / `16`) | `0.835` / `1.939 ms` | `1.810` / `4.642 ms` (JAX) | **`2.17×` / `2.39×`** | `198.1 MB` | `verts = 1.19e-7`, `joints = 0.0` |
| `GNMShapeMLX Body` (37K verts, 88-joint rig) | compiled Metal | `gnm_jax` (16 random) | — | — | `verts = 4.77e-7`, `joints = 1.19e-7`, `tfs = 4.77e-7` |
| `MLXFitter` (400 steps, single face) | `3.620 s` | 2,000-step JAX golden | — | `161.4 MB` | RMSE `10.654 px → 1.697 px` |

### 2. Full-Body + Hands + Face 3D Mocap (`448`-Frame `30 fps` Vertical Dance Clip)

| Metric (Evaluated across all `30,584` exterior skin vertices) | Measured Result |
| :--- | :--- |
| Cross-topology rest correspondence median | **`3.48 mm`** (`head 1.93 / LH 4.26 / RH 3.96 / body 5.10 mm`) |
| Stage A (`5`-keyframe 352-dim identity lock) | **`4.33 s`** (`15.1 mm` keyframe loss) |
| Stage B (`448`-frame `mx.compile` tracking, `6,144` stratified verts) | **`40.62 s`** (**`11.03 fps`**, **`0.744 GB`** peak MLX RAM) |
| Full-sequence 3D vertex error — **All Skin (Median / Mean / p95)** | **`9.11 mm`** / `12.87 mm` / `35.98 mm` |
| Per-part 3D median error — **Head / Left Hand / Right Hand / Body** | **`5.96 mm`** / **`8.34 mm`** / **`8.75 mm`** / **`14.48 mm`** |
| Compact 5-layer motion asset size (`motion_gnm_body.npz`) | **`0.88 MB`** (`112×` smaller than raw mesh caches) |

## Photorealistic Suit Avatar & Real-Time WebGL Lookdev (`v0.4.0`)

`mlx-gnm-studio` ships with a real-time Three.js WebGL lookdev stack (`mlx_gnm/mocap/static/humanoit_shaders.js` + `skin_lookdev.js`) featuring:
- **d'Eon 6-Gaussian Pre-Integrated `(cos θ × curvature)` Skin SSS LUT** + dual-lobe GGX sebum specular + thin-rim translucency + vellus fuzz
- **Distance-adaptive tiled micro-pore & worsted-wool twill detail normals** (`fwidth`-faded) + **live ARKit-driven Smile/Frown dynamic wrinkle normal maps** (`elon_wrinkle_smile.png`, `elon_wrinkle_frown.png`)
- **Optical Eye & Cornea Shader**: `IOR 1.336` corneal refraction parallax, opposite-side iris caustic crescent, upper-eyelid ambient contact shadow, and analytical softbox catchlights
- **Kajiya-Kay dual-lobe anisotropic hair sheen**, **3-point portrait studio lighting**, **`22°` (85mm) telephoto face closeup**, and **real-time swing-twist + 2nd-order necktie/coat-hem spring physics**

Large binary `.glb` assets and raw reference photos (`_sources/`) are excluded from Git. Download the flagship **`65`-bone / `51`-ARKit / `46,027`-head-vert** tailored-suit avatar (`70.74 MB`) from GitHub Releases directly into `outputs/studio_avatars/humanoit_drop/` (auto-detected with zero restart):

```bash
mkdir -p outputs/studio_avatars/humanoit_drop
curl -fL \
  "https://github.com/vanch007/mlx-gnm/releases/download/v0.4.0-photoreal-avatar/Elon_Musk_Suit_GNMHead.glb" \
  -o outputs/studio_avatars/humanoit_drop/Elon_Musk_Suit_GNMHead.glb
```

Then open http://127.0.0.1:8788/ (after launching `mlx-gnm-studio`) and select **`Humanoit · Elon_Musk_Suit_GNMHead`** in the character picker.

## Apple Silicon Unified Memory Tier Guidance

| Mac Unified RAM | Recommended Configuration |
| :--- | :--- |
| **16 GB** | `GNM Body` 3D fitting (`0.74 GB` peak MLX) + `glr_edge_xxs` + `gmr_vit_large` (loaded sequentially) |
| **24 GB** | Full `GNM Head` (`~3.5 GB` peak with `mx.clear_cache()`) + `GNM Body` 3D mocap + Blender Cycles |
| **32–64 GB** | Simultaneous `SAM 3D Body` + `GMR vit_large` + `GNM Body` fitting + Blender Cycles Metal GPU |
| **128 GB+** | Full FP32 pipeline + multi-variant 30 fps Blender Cycles showcases with ample headroom |

## License & Attribution

Code in `mlx-gnm` is licensed under the **Apache License 2.0**.

Portions of the parametric shape math, loss definitions, semantic samplers, and model architecture are adapted from **Google LLC**'s Apache-2.0 licensed repositories:
- [`google/GNM`](https://github.com/google/GNM) (code & semantic samplers, Apache-2.0)
- [`google/gnm-v4`](https://huggingface.co/google/gnm-v4) (`gnm_head.npz` & `gnm_body.npz`, Apache-2.0)
- [`google/gnm-expression-mapper-v4`](https://huggingface.co/google/gnm-expression-mapper-v4) (TFLite MLP, Apache-2.0)

Converted `.safetensors` / `graph.json` artifacts produced by `tools/convert_tflite_to_mlx.py` are reformatted derivatives of those Apache-2.0 weights and retain full Google LLC copyright and attribution notices.

## Author

- **X (Twitter)**: [@vanchYe](https://x.com/vanchYe) — Mac Local AI / Apple Silicon MLX benchmarks & ports
- **GitHub**: [vanch007](https://github.com/vanch007)
