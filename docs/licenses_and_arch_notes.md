# GNM License Audit & Architecture Notes (Phase 1–3 MLX Reference)

> Sources inspected read-only via public GitHub (`google/GNM` `main`) and Hugging Face APIs on 2026-12-21.

---

## 1. License & Weight Redistribution Audit

| Asset | Source | Gated | License | Redistribution / Commercial Use |
| :--- | :--- | :---: | :--- | :--- |
| **`google/GNM`** (code) | [github.com/google/GNM](https://github.com/google/GNM) | No | **Apache-2.0** | Permitted with copyright/license notice & modification disclosure |
| **`google/gnm-v4`** (`v4_0/gnm_head.npz`, `v4_0/gnm_openxr_head.npz`) | [huggingface.co/google/gnm-v4](https://huggingface.co/google/gnm-v4) | No | **Apache-2.0** | Permitted (README explicitly notes academic & commercial use) |
| **`google/gnm-v3`** (`v3_0/gnm_head.npz`, `v3_0/gnm_openxr_head.npz`) | [huggingface.co/google/gnm-v3](https://huggingface.co/google/gnm-v3) | No | **Apache-2.0** | Permitted (same terms as v4) |
| **`google/gnm-expression-mapper-v4`** (`v4_0/tflite/gnm_head_pca_to_openxr/model.tflite`, `metadata.json`) | [huggingface.co/google/gnm-expression-mapper-v4](https://huggingface.co/google/gnm-expression-mapper-v4) | No | **Apache-2.0** | Permitted (fp32 MLP, 2.58 MiB, `[1, 383] -> [1, 68]`; no biometric/medical claims) |

**Extra clauses noted in `gnm-expression-mapper-v4` model card:**
- Intended use: real-time conversion of GNM v4.0 `HEAD` PCA expression coeffs to 68 OpenXR `XR_ANDROID_face_tracking` blendshapes (`[0.0, 1.0]`, 8 `eyes_look_*` channels masked to `0.0`).
- Out-of-scope: biometric identification and medical diagnostics.

**Recommendation for `mlx-gnm`:**
- **Public redistribution of converted MLX weights is legally permitted under Apache-2.0**, provided we: (1) include the Apache-2.0 `LICENSE` text, (2) retain Google LLC copyright/attribution notices, and (3) state clearly that weights were converted/reformatted (e.g., TFLite/NPZ -> MLX safetensors).
- **Recommended repo strategy:** Do **not** commit multi-GB weights to Git. Ship a reproducible **local conversion script** (`tools/convert_*.py`) that downloads the official Apache-2.0 artifacts from Hugging Face and converts them locally. If publishing pre-converted MLX weights later, host them on Hugging Face with Apache-2.0 metadata and full attribution.

---

## 2. Parametric Shape Model: `gnm/shape/gnm_jax.py` & `gnm_xnp.py`

`gnm_jax.GNM` is a thin JAX subclass of `gnm_xnp.GNM` (overrides `_get_np_module() -> jnp` and `compute_vertex_normals`).

### Dimension Legend
- `N` / `[A1, ..., An]`: optional leading batch dims
- `V`: vertices, `J`: control joints, `D`: deformation joints (when `deformation_rig` is set)
- `I`: identity basis dim, `E`: expression basis dim
- `Q`: quads, `T`: triangles, `G`: vertex groups, `L`: landmarks

### Core Array Attributes & Shapes
| Attribute | Shape | Notes |
| :--- | :--- | :--- |
| `template_vertex_positions` | `(V, 3)` | Rest-pose vertices |
| `template_joint_positions` | `(J, 3)` | Rest-pose joint locations |
| `vertex_identity_basis` | `(I, V, 3)` | Linear identity blendshapes |
| `joint_identity_basis` | `(I, J, 3)` | Identity offsets for joints |
| `expression_basis` | `(E, V, 3)` | Expression blendshapes (383 for v4 `HEAD`) |
| `joint_parent_indices` | `(J,)` | Kinematic tree parent index |
| `skinning_weights` | `(J, V)` | LBS weights (`deformation_rig.skinning_weights` used if rig attached) |
| `pose_correctives_regressor` | `(9*J, 3*V)` or `None` | Linear pose corrective offsets |
| `bone_aligned_template_joint_orientations` | `(J, 3, 3)` | Defaults to identity if absent in npz |
| `rotation_frame` | `JointRotationFrame` | `BONE_ALIGNED` or `WORLD_ALIGNED` (default) |
| `joint_regressor` | `(J, V)` | Vertices -> joints |
| `vertex_groups` | `(G, V)` | Named semantic masks (lips, teeth, tongue, cheeks, etc.) |
| `quads` / `triangles` | `(Q, 4)` / `(T, 3)` | Mesh topology |

### Forward Pass & Kinematics / LBS Contract
```python
def __call__(
    self,
    identity:    float[..., I] | None = None,   # defaults to zeros
    expression:  float[..., E] | None = None,   # defaults to zeros
    rotations:   float[..., J, 3] | None = None,# axis-angle; zeros if None
    translation: float[..., 3] | None = None,   # root translation; zeros if None
) -> float[..., V, 3]
```
Execution order inside `GNM.__call__`:
1. `vertices = vertex_positions_bind_pose(identity, expression)` -> `(..., V, 3)`
2. `joints = joint_positions_bind_pose(identity)` -> `(..., J, 3)`
3. `vertices = vertices + compute_pose_correctives(rotations)` -> if `rotation_frame == BONE_ALIGNED`, convert rotations to world-aligned first; returns zeros if `pose_correctives_regressor is None`.
4. `vertex_positions_world(vertices, joints, rotations, translation)` -> `(..., V, 3)`:
   - Converts `BONE_ALIGNED -> WORLD_ALIGNED` rotations before FK/twist.
   - If `deformation_rig is None`: direct `linear_blend_skinning(vertices, joints, rotations, translation, skinning_weights, joint_parent_indices)`.
   - If `deformation_rig` is set: runs FK on `J` control joints, computes `(..., D, 4, 4)` deformation joint transforms (including twist drivers), optionally gathers `joints` via `rig.control_joint_indices`, and calls `apply_linear_blend_skinning_with_transforms`.

Other key methods to mirror in `mlx_gnm/shape/`:
- `vertices_and_landmarks(landmarks_type, identity, expression, rotations, translation) -> (vertices[..., V, 3], landmarks[..., L, 3])` (barycentric gather + weighted sum).
- `joint_transforms_world(joints, rotations, translation) -> (..., J, 4, 4)` (always world-aligned 3×3 block).
- `get_posed_joint_transforms(identity, rotations, translation) -> (..., J, 4, 4)` (right-multiplies by template bone orientation when `BONE_ALIGNED`).
- `compute_vertex_normals(vertices) -> (..., V, 3)` (area-weighted triangle cross-product scatter-add, L2-normalized with `max(norm, 1e-8)`).

---

## 3. First-Order Fitter: `first_order_fitter.py` & `losses/*.py`

### `FirstOrderFitter` Execution Flow
- Subclasses `Processor`; fields: `stages: tuple[StageConfig, ...]`, `forward_fn`, `losses: tuple[LossTerm, ...]`, `metrics`, `logger`, `verbose`.
- `fit(collection, parameters) -> StageFittingResult`:
  - Validates `stages` non-empty and `collection.image_size == parameters.camera.image_size`.
  - Runs `fit_stage()` sequentially across `self.stages`, threading `parameters` and summing `num_steps_executed`.
- `fit_stage(parameters, stage_config, collection, stage_index) -> StageFittingResult`:
  - Configures `active_losses` via `disabled_terms` and `overrides` (`StageConfig.overrides`).
  - Wraps optimizer with `freeze_zero_grads()` semantics (per-slice Optax state).
  - Default optimizer factory in presets: `Adam(b1=0.95, b2=0.99)` with `warmup_cosine_schedule` (5% linear warmup `1e-3 -> 3e-2`, cosine decay `-> 6e-4`).
  - Supports `EarlyStopper` (`DIVERGED` on non-finite loss, `CONVERGED` via `convergence_atol=1e-6`, `convergence_rtol=1e-5`).
  - Supports `sampler` resets (e.g. `ChunkSampler` for video).

### Default Stage Presets (`gnm/prediction/fitter/scenarios/presets.py`)
| Scenario | Stage(s) | Steps | LR | Trainable / Key Overrides | Temporal Terms |
| :--- | :--- | :---: | :--- | :--- | :---: |
| `SINGLE_PERSON_IMAGE` | `full_fine_tuning` | 2,000 | warmup-cosine | identity, expression, rotations, translation | Disabled |
| `SINGLE_PERSON_IMAGES` | `full` | 2,000 | warmup-cosine | shared identity; per-image expr/rot/trans | Disabled |
| `INDEPENDENT_IMAGES` | 1. `rigid_alignment` | 200 | `1e-2` | `gnm.rotations`, `gnm.translation` only | Disabled |
| | 2. `independent_fitting` | 1,800 | warmup-cosine | identity, expression, rotations, translation | Disabled |
| `SINGLE_PERSON_VIDEO` | 1. `calibration` | 2,000 | warmup-cosine | `UniformFrameSampler(max_frames=100)`, `expression_prior.weight=1.0` | Disabled |
| | 2. `temporal_fitting` | 2,000/chunk | warmup-cosine | `ChunkSampler(chunk_size=65, overlap=1, freeze_overlap=True)`; freezes `identity` & `camera.focal_length` | Enabled |

### Canonical Loss Terms (`gnm/prediction/fitter/losses/face_losses.py` -> `build_face_loss`)
All terms inherit from `base.LossTerm` (`weight`, `name`, `weight_name`, `with_overrides()`) and receive inputs routed from `FittingContext(collection, parameters, forward_output, step)`.

| Loss Term Name | Class | Default Weight | File | Purpose |
| :--- | :--- | :---: | :--- | :--- |
| `landmark_reprojection` | `LandmarkReprojectionLoss` | `2.0` | `landmark.py` | Weighted 2D landmark reprojection error (supports `L1Robustifier`/`L2Robustifier` from `kernels.py`) |
| `identity_prior` | `IdentityPriorLoss` | `1e-3` | `priors.py` | Identity L2 prior with region weighting (default `{'teeth': 100.0}`) |
| `expression_prior` | `ExpressionPriorLoss` | `5e-2` | `priors.py` | Expression coefficient L2 prior |
| `pose_prior` | `JointPosePriorLoss` | `1e-1` | `priors.py` | Articulated joint rotation prior (`exclude_root=True`, optional per-joint weights) |
| `expression_temporal` | `TemporalLoss` | `0.0` | `temporal.py` | Order-1 finite diff on `parameters.gnm.expression.value` |
| `pose_temporal` | `TemporalRotationLoss` | `1.0` | `temporal.py` | Order-1 finite diff on `joint_transforms` 3×3 rotations (per-joint: eyes `0.1`, jaw `1.0`, other `10.0`) |
| `translation_temporal` | `TemporalLoss` | `1e4` | `temporal.py` | Order-1 finite diff on `parameters.gnm.translation.value` |
| `temporal_vertex_velocity` | `TemporalVertexVelocityLoss` | `5e4` | `temporal.py` | Order-1 finite diff on `just_expression_vertices` (`weight_name="temporal_vertices"`) |
| `temporal_vertex_acceleration` | `TemporalVertexAccelerationLoss` | `5e4` | `temporal.py` | Order-2 finite diff on `just_expression_vertices` (`weight_name="temporal_vertices"`) |
| `sticky_lips` *(anatomical)* | `StickyLipsLoss` | `1e-3` | `sticky_lips.py` | Smooth-ramp penalty on small upper/lower lip gaps (`gap_size=0.0015`, scaled by `2.0`) |
| `eyeball_contact` *(anatomical)* | `EyeballCollisionLoss` | `1e5` | `eyeball_collision.py` | Eyelid-eyeball `CollisionKind.CONTACT` squared distance error |
| `eyeball_intersection` *(anatomical)* | `EyeballCollisionLoss` | `1e5` | `eyeball_collision.py` | Eyelid-eyeball `CollisionKind.INTERSECTION` squared distance error |
| `lower_teeth_intersection`, `upper_teeth_intersection` *(anatomical)* | `ConvexHullIntersectionLoss` | `1e8` | `convex_hull.py` | Signed-distance penetration against mouth query groups (192 pts, `padding=0.002`, `weight_name="teeth_intersection"`) |
| `tongue_{tip,middle,back}_intersection` *(anatomical)* | `ConvexHullIntersectionLoss` | `1e5` | `convex_hull.py` | Signed-distance penetration against mouth query groups (400 pts, `padding=0.002`, `weight_name="tongue_intersection"`) |

Helper modules: `composite.py` (`LossOutput`, `compute_total_loss`, `configure_loss_terms`), `context.py` (`FittingContext`), `kernels.py` (`RobustKernelType`, `Robustifier`, `L1Robustifier`, `L2Robustifier`).

---

## 4. Predictor Backend Interface: `gnm/prediction/predictors/backends/base.py`

All MLX inference backends (`mlx_gnm/backends/`) should conform to `InferenceBackend` — **NumPy in, NumPy out**, stateless with respect to selected signature (thread-safe across concurrent callers):

```python
class Accelerator(enum.StrEnum):
    CPU = "cpu"
    GPU = "gpu"

@dataclasses.dataclass(frozen=True, kw_only=True)
class BackendOptions:
    accelerator: Accelerator | str = Accelerator.CPU

@dataclasses.dataclass(frozen=True, kw_only=True)
class ArraySpec:
    shape: tuple[int | None, ...]  # None = dynamic dim, () = scalar
    dtype: np.dtype

class InferenceBackend(abc.ABC):
    @classmethod
    @abc.abstractmethod
    def from_path(cls, path: PathLike, *, options: BackendOptions | None = None) -> Self: ...

    @abc.abstractmethod
    def __call__(self, inputs: Mapping[str, np.ndarray], *, signature: str) -> dict[str, np.ndarray]: ...

    @property
    @abc.abstractmethod
    def signature_names(self) -> tuple[str, ...]: ...

    @abc.abstractmethod
    def get_input_spec(self, *, signature: str) -> Mapping[str, ArraySpec]: ...

    @abc.abstractmethod
    def get_output_spec(self, *, signature: str) -> Mapping[str, ArraySpec]: ...
```

Helper: `resolve_backend_options(*, accelerator=None, backend_options=None) -> BackendOptions | None` (raises `ValueError` if both are passed).

**Note for Phase 2/3 MLX backend:** Convert `np.ndarray` inputs to `mx.array` inside `__call__`, run MLX on Metal GPU (`Accelerator.GPU`), evaluate (`mx.eval`), and return `dict[str, np.ndarray]` keyed by exact signature output names.
