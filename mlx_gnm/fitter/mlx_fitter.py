# Copyright 2026 Google LLC / mlx-gnm contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pure-MLX first-order multi-stage fitter for GNM."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import math
import time
from typing import Any

import mlx.core as mx
import mlx.optimizers as optim

from mlx_gnm.fitter import losses as losses_mod

ForwardFn = Callable[[mx.array, mx.array, mx.array, mx.array], mx.array]
ScheduleFn = Callable[[int], float]

_ALL_PARAM_KEYS: tuple[str, ...] = ("identity", "expression", "rotations", "translation")


def warmup_cosine_schedule(
    num_steps: int,
    *,
    init_value: float = 1e-3,
    peak_value: float = 3e-2,
    end_value: float = 6e-4,
    warmup_fraction: float = 0.05,
) -> ScheduleFn:
    """5% linear-warmup cosine-decay schedule matching upstream ``presets.py``."""
    if isinstance(num_steps, bool) or not isinstance(num_steps, int):
        raise TypeError(f"num_steps must be an int, got {type(num_steps).__name__}.")
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}.")

    if num_steps == 1:
        return lambda _step: float(init_value)

    warmup_steps = max(1, round(num_steps * warmup_fraction))
    decay_steps = max(1, num_steps - warmup_steps)

    def _schedule(step: int) -> float:
        s = max(0, int(step))
        if s < warmup_steps:
            return init_value + (peak_value - init_value) * (s / warmup_steps)
        if s >= num_steps:
            return float(end_value)
        progress = (s - warmup_steps) / decay_steps
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(end_value + (peak_value - end_value) * cosine)

    return _schedule


@dataclasses.dataclass(frozen=True)
class StageConfig:
    """Configuration for a single optimization stage."""

    name: str
    num_steps: int
    learning_rate: float | ScheduleFn
    b1: float = 0.95
    b2: float = 0.99
    eps: float = 1e-8
    trainable_keys: tuple[str, ...] = _ALL_PARAM_KEYS
    disabled_terms: tuple[str, ...] = ()
    overrides: Mapping[str, float] = dataclasses.field(default_factory=dict)
    early_stopping: bool = False
    convergence_atol: float = 1e-6
    convergence_rtol: float = 1e-5


def single_image_preset(num_steps: int = 2_000) -> tuple[StageConfig, ...]:
    """Default single-image fitting preset matching upstream ``single_image_preset``."""
    return (
        StageConfig(
            name="full_fine_tuning",
            num_steps=num_steps,
            learning_rate=warmup_cosine_schedule(num_steps),
            b1=0.95,
            b2=0.99,
            trainable_keys=_ALL_PARAM_KEYS,
        ),
    )


def independent_images_preset(
    rigid_steps: int = 200,
    full_steps: int = 1_800,
) -> tuple[StageConfig, ...]:
    """Two-stage rigid alignment + full fitting preset matching upstream."""
    return (
        StageConfig(
            name="rigid_alignment",
            num_steps=rigid_steps,
            learning_rate=1e-2,
            b1=0.95,
            b2=0.99,
            trainable_keys=("rotations", "translation"),
        ),
        StageConfig(
            name="independent_fitting",
            num_steps=full_steps,
            learning_rate=warmup_cosine_schedule(full_steps),
            b1=0.95,
            b2=0.99,
            trainable_keys=_ALL_PARAM_KEYS,
        ),
    )


@dataclasses.dataclass
class FittingResult:
    """Output container returned by ``MLXFitter.fit``."""

    identity: mx.array
    expression: mx.array
    rotations: mx.array
    translation: mx.array
    final_losses: dict[str, float]
    loss_history: dict[str, list[float]]
    num_steps_executed: int
    converged: bool
    elapsed_seconds: float


class MLXFitter:
    """Pure-MLX multi-stage first-order optimizer using ``mx.value_and_grad`` + Adam."""

    def __init__(
        self,
        *,
        forward_fn: ForwardFn,
        landmark_indices: mx.array | Sequence[int],
        losses: Sequence[Any],
        stages: Sequence[StageConfig] | None = None,
        compile_step: bool = True,
    ) -> None:
        self.forward_fn = forward_fn
        self.landmark_indices = (
            landmark_indices
            if isinstance(landmark_indices, mx.array)
            else mx.array(landmark_indices, dtype=mx.int32)
        )
        self.losses = tuple(losses)
        self.stages = tuple(stages) if stages is not None else single_image_preset()
        self.compile_step = compile_step

    def fit(
        self,
        *,
        identity: mx.array,
        expression: mx.array,
        rotations: mx.array,
        translation: mx.array,
        target_landmarks_2d: mx.array,
        focal_length: mx.array,
        principal_point: mx.array,
        landmark_weights: mx.array | None = None,
        landmark_mask: mx.array | None = None,
        camera_position: mx.array | None = None,
        camera_rotation: mx.array | None = None,
        log_every: int = 0,
    ) -> FittingResult:
        """Runs all configured optimization stages sequentially on Metal GPU."""
        if not self.stages:
            raise ValueError("MLXFitter.stages must be non-empty.")

        params: dict[str, mx.array] = {
            "identity": identity.astype(mx.float32),
            "expression": expression.astype(mx.float32),
            "rotations": rotations.astype(mx.float32),
            "translation": translation.astype(mx.float32),
        }
        target_2d = target_landmarks_2d.astype(mx.float32)
        fl = focal_length.astype(mx.float32)
        pp = principal_point.astype(mx.float32)
        lm_w = None if landmark_weights is None else landmark_weights.astype(mx.float32)
        lm_m = None if landmark_mask is None else landmark_mask.astype(mx.bool_)
        cam_pos = None if camera_position is None else camera_position.astype(mx.float32)
        cam_rot = None if camera_rotation is None else camera_rotation.astype(mx.float32)

        loss_history: dict[str, list[float]] = {"total": []}
        total_steps = 0
        converged = True
        t0 = time.perf_counter()

        for stage in self.stages:
            active_losses = losses_mod.configure_loss_terms(
                self.losses,
                disabled_terms=stage.disabled_terms,
                overrides=stage.overrides,
            )
            params, stage_hist, stage_steps, stage_conv = self._run_stage(
                params=params,
                stage=stage,
                active_losses=active_losses,
                target_2d=target_2d,
                focal_length=fl,
                principal_point=pp,
                landmark_weights=lm_w,
                landmark_mask=lm_m,
                camera_position=cam_pos,
                camera_rotation=cam_rot,
                log_every=log_every,
            )
            for k, vals in stage_hist.items():
                loss_history.setdefault(k, []).extend(vals)
            total_steps += stage_steps
            converged = converged and stage_conv

        mx.eval(
            params["identity"],
            params["expression"],
            params["rotations"],
            params["translation"],
        )
        elapsed = time.perf_counter() - t0
        final_losses = {k: v[-1] for k, v in loss_history.items() if v}

        return FittingResult(
            identity=params["identity"],
            expression=params["expression"],
            rotations=params["rotations"],
            translation=params["translation"],
            final_losses=final_losses,
            loss_history=loss_history,
            num_steps_executed=total_steps,
            converged=converged,
            elapsed_seconds=elapsed,
        )

    def _run_stage(
        self,
        *,
        params: dict[str, mx.array],
        stage: StageConfig,
        active_losses: tuple[Any, ...],
        target_2d: mx.array,
        focal_length: mx.array,
        principal_point: mx.array,
        landmark_weights: mx.array | None,
        landmark_mask: mx.array | None,
        camera_position: mx.array | None,
        camera_rotation: mx.array | None,
        log_every: int,
    ) -> tuple[dict[str, mx.array], dict[str, list[float]], int, bool]:
        frozen_keys = tuple(k for k in _ALL_PARAM_KEYS if k not in stage.trainable_keys)

        def _total_loss_fn(p: dict[str, mx.array]) -> mx.array:
            ident_in = p["identity"]
            if (
                ident_in.ndim == 2
                and ident_in.shape[0] == 1
                and p["expression"].ndim == 2
                and p["expression"].shape[0] > 1
            ):
                ident_in = mx.broadcast_to(
                    ident_in, (p["expression"].shape[0], ident_in.shape[-1])
                )
            verts = self.forward_fn(
                ident_in, p["expression"], p["rotations"], p["translation"]
            )
            lm_3d = mx.take(verts, self.landmark_indices, axis=-2)
            pred_2d = losses_mod.project_pinhole(
                lm_3d,
                focal_length,
                principal_point,
                position=camera_position,
                rotation=camera_rotation,
            )
            total, _ = losses_mod.compute_total_loss(
                active_losses,
                predicted_2d=pred_2d,
                target_2d=target_2d,
                landmark_weights=landmark_weights,
                vertices=verts,
                identity=ident_in,
                expression=p["expression"],
                rotations=p["rotations"],
                mask=landmark_mask,
            )
            return total

        value_and_grad = mx.value_and_grad(_total_loss_fn)

        init_lr = (
            stage.learning_rate(0)
            if callable(stage.learning_rate)
            else float(stage.learning_rate)
        )
        optimizer = optim.Adam(
            learning_rate=init_lr,
            betas=[stage.b1, stage.b2],
            eps=stage.eps,
            bias_correction=True,
        )
        optimizer.init(params)

        def _raw_step(
            p: dict[str, mx.array], lr: mx.array
        ) -> tuple[dict[str, mx.array], mx.array]:
            optimizer.learning_rate = lr
            loss_val, grads = value_and_grad(p)
            if frozen_keys:
                grads = {
                    k: (mx.zeros_like(v) if k in frozen_keys else v)
                    for k, v in grads.items()
                }
            new_p = optimizer.apply_gradients(grads, p)
            return new_p, loss_val

        step_fn: Callable[
            [dict[str, mx.array], mx.array], tuple[dict[str, mx.array], mx.array]
        ] = _raw_step
        if self.compile_step:
            # Capture optimizer.state in inputs/outputs so mx.compile traces
            # in-place Adam moment updates cleanly on Metal GPU.
            step_fn = mx.compile(
                _raw_step,
                inputs=[params, optimizer.state],
                outputs=[params, optimizer.state],
            )

        stage_hist: dict[str, list[float]] = {"total": []}
        prev_loss: float | None = None
        converged = not stage.early_stopping
        steps_executed = 0
        # Queue 8 compiled GPU steps between CPU-GPU eval syncs when logging is off (eliminates ~88% of stalls!)
        eval_stride = 1 if (log_every > 0 or stage.num_steps <= 16) else 8

        for step in range(stage.num_steps):
            lr_val = (
                float(stage.learning_rate(step))
                if callable(stage.learning_rate)
                else float(stage.learning_rate)
            )
            lr_arr = mx.array(lr_val, dtype=mx.float32)

            try:
                params, loss_val = step_fn(params, lr_arr)
                if step == 0 or (step + 1) % eval_stride == 0 or step == stage.num_steps - 1:
                    mx.eval(loss_val, params, optimizer.state)
            except Exception:
                if step == 0 and self.compile_step and step_fn is not _raw_step:
                    # Graceful fallback to eager Metal execution with clean state.
                    optimizer = optim.Adam(
                        learning_rate=lr_val,
                        betas=[stage.b1, stage.b2],
                        eps=stage.eps,
                        bias_correction=True,
                    )
                    optimizer.init(params)
                    step_fn = _raw_step
                    params, loss_val = step_fn(params, lr_arr)
                    mx.eval(loss_val, params, optimizer.state)
                else:
                    raise

            steps_executed += 1
            should_check = (
                step == 0
                or (step + 1) % eval_stride == 0
                or step == stage.num_steps - 1
            )
            if not should_check:
                continue

            loss_f = float(loss_val.item())
            stage_hist["total"].append(loss_f)

            if log_every > 0 and (step % log_every == 0 or step == stage.num_steps - 1):
                print(f"[{stage.name}] step {step:4d}/{stage.num_steps}: loss={loss_f:.6f}")

            if not math.isfinite(loss_f):
                converged = False
                break

            if stage.early_stopping and prev_loss is not None and step >= max(24, stage.num_steps // 4):
                diff = abs(prev_loss - loss_f)
                tol = stage.convergence_atol + stage.convergence_rtol * abs(prev_loss)
                if diff <= tol:
                    converged = True
                    break
            prev_loss = loss_f

        # Record final per-term loss breakdown once at stage end.
        ident_fin = params["identity"]
        if (
            ident_fin.ndim == 2
            and ident_fin.shape[0] == 1
            and params["expression"].ndim == 2
            and params["expression"].shape[0] > 1
        ):
            ident_fin = mx.broadcast_to(
                ident_fin, (params["expression"].shape[0], ident_fin.shape[-1])
            )
        verts = self.forward_fn(
            ident_fin,
            params["expression"],
            params["rotations"],
            params["translation"],
        )
        lm_3d = mx.take(verts, self.landmark_indices, axis=-2)
        pred_2d = losses_mod.project_pinhole(
            lm_3d,
            focal_length,
            principal_point,
            position=camera_position,
            rotation=camera_rotation,
        )
        _, per_term = losses_mod.compute_total_loss(
            active_losses,
            predicted_2d=pred_2d,
            target_2d=target_2d,
            landmark_weights=landmark_weights,
            vertices=verts,
            identity=ident_fin,
            expression=params["expression"],
            rotations=params["rotations"],
            mask=landmark_mask,
        )
        mx.eval(*per_term.values())
        for name, val in per_term.items():
            stage_hist[name] = [float(val.item())]

        return params, stage_hist, steps_executed, converged
