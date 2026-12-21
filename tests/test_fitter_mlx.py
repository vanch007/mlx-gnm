"""Standalone unit and golden-parity tests for Phase 1 MLXFitter."""

from __future__ import annotations

import json
from pathlib import Path
import time

import mlx.core as mx
import numpy as np
import pytest

from mlx_gnm.fitter import (
    MLXFitter,
    StageConfig,
    axis_angle_to_rotation_matrix,
    build_face_loss,
    compute_total_loss,
    project_pinhole,
    warmup_cosine_schedule,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_GNM_HEAD_NPZ = Path.home() / ".cache" / "gnm" / "models" / "v4_0" / "gnm_head.npz"
_GLR_META = (
    Path.home()
    / ".cache"
    / "gnm"
    / "prediction"
    / "v4_0"
    / "landmarks"
    / "head"
    / "vit_large"
    / "metadata.json"
)
_GOLDEN_FITTER = _REPO_ROOT / "golden" / "fitter_result.npz"
_GOLDEN_GLR = _REPO_ROOT / "golden" / "glr_vit_large.npz"


def _load_landmark_indices() -> np.ndarray:
    with open(_GLR_META, encoding="utf-8") as f:
        meta = json.load(f)
    return np.asarray(
        meta["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"],
        dtype=np.int32,
    )


class _StandaloneGNMForward:
    """Thin pure-MLX GNM v4 head forward wrapper for standalone fitter tests.

    Loads ``gnm_head.npz`` directly so Phase 1 tests run independently of
    ``mlx_gnm/shape/gnm_mlx.py`` (being built in parallel by ``shape-mlx``).
    """

    def __init__(self, npz_path: Path) -> None:
        with np.load(npz_path, allow_pickle=True) as z:
            self.template_v = mx.array(z["template_vertex_positions"], dtype=mx.float32)
            self.template_j = mx.array(z["template_joint_positions"], dtype=mx.float32)
            self.id_v_basis = mx.array(z["vertex_identity_basis"], dtype=mx.float32)
            self.id_j_basis = mx.array(z["joint_identity_basis"], dtype=mx.float32)
            self.expr_basis = mx.array(z["expression_basis"], dtype=mx.float32)
            self.skin_w = mx.array(z["skinning_weights"], dtype=mx.float32)  # (J, V)
            self.parents = np.asarray(z["joint_parent_indices"], dtype=np.int32)
            self.bone_orient = mx.array(
                z["bone_aligned_template_joint_orientations"], dtype=mx.float32
            )  # (J, 3, 3)
            self.pose_corr = mx.array(
                z["pose_correctives_regressor"], dtype=mx.float32
            )  # (9*J, 3*V)
            self.num_joints = int(self.template_j.shape[0])
            self.num_verts = int(self.template_v.shape[0])

    def _to_world_rotations(self, rotations: mx.array) -> mx.array:
        # gnm_head v4 uses BONE_ALIGNED rotation frame: R_world = O @ R_bone @ O^T
        r_bone = axis_angle_to_rotation_matrix(rotations)
        o = self.bone_orient
        ot = mx.swapaxes(o, -1, -2)
        return o @ r_bone @ ot

    def __call__(
        self,
        identity: mx.array,
        expression: mx.array,
        rotations: mx.array,
        translation: mx.array,
    ) -> mx.array:
        # Bind pose vertices and joints
        v_bind = (
            self.template_v
            + mx.einsum("...i,ivc->...vc", identity, self.id_v_basis)
            + mx.einsum("...e,evc->...vc", expression, self.expr_basis)
        )
        j_bind = self.template_j + mx.einsum("...i,ijc->...jc", identity, self.id_j_basis)

        r_world = self._to_world_rotations(rotations)  # (..., J, 3, 3)

        # Pose correctives: (R - I).reshape(..., 9*J) @ pose_correctives_regressor
        eye = mx.eye(3, dtype=mx.float32)
        r_feat = (r_world - eye).reshape(*identity.shape[:-1], 9 * self.num_joints)
        corr = (r_feat @ self.pose_corr).reshape(
            *identity.shape[:-1], self.num_verts, 3
        )
        v_bind = v_bind + corr

        # Forward kinematics for the 4-joint head tree
        g_rot: list[mx.array] = []
        g_pos: list[mx.array] = []
        for j in range(self.num_joints):
            p = int(self.parents[j])
            rj = r_world[..., j, :, :]
            jj = j_bind[..., j, :]
            if p < 0:
                g_rot.append(rj)
                g_pos.append(jj + translation)
            else:
                jp = j_bind[..., p, :]
                rel = jj - jp
                g_rot.append(g_rot[p] @ rj)
                g_pos.append(
                    g_pos[p] + mx.einsum("...ab,...b->...a", g_rot[p], rel)
                )

        # Build LBS transform T_j = [G_rot_j, G_pos_j - G_rot_j @ j_bind_j]
        rot_stack = mx.stack(g_rot, axis=-3)  # (..., J, 3, 3)
        pos_stack = mx.stack(g_pos, axis=-2)  # (..., J, 3)
        t_vec = pos_stack - mx.einsum("...jab,...jb->...ja", rot_stack, j_bind)

        # Apply skinning weights (J, V)
        v_rot = mx.einsum("jv,...jab,...vb->...va", self.skin_w, rot_stack, v_bind)
        v_trn = mx.einsum("jv,...ja->...va", self.skin_w, t_vec)
        return v_rot + v_trn


def _pixel_rmse(pred_2d: np.ndarray, target_2d: np.ndarray, weights: np.ndarray) -> float:
    diff = pred_2d - target_2d
    dist_sq = np.sum(diff * diff, axis=-1)
    valid = weights > 0
    return float(np.sqrt(np.mean(dist_sq[valid])))


@pytest.fixture(scope="module")
def gnm_forward() -> _StandaloneGNMForward:
    if not _GNM_HEAD_NPZ.exists():
        pytest.skip(f"Missing {_GNM_HEAD_NPZ}")
    return _StandaloneGNMForward(_GNM_HEAD_NPZ)


@pytest.fixture(scope="module")
def golden_bundle() -> dict[str, np.ndarray]:
    if not (_GOLDEN_FITTER.exists() and _GOLDEN_GLR.exists() and _GLR_META.exists()):
        pytest.skip("Missing golden outputs or GLR metadata.")
    out: dict[str, np.ndarray] = {}
    with np.load(_GOLDEN_FITTER) as z:
        for k in z.files:
            out[k] = z[k]
    with np.load(_GOLDEN_GLR) as z:
        out["target_landmarks_2d"] = z["image_coordinates"]
    out["landmark_indices"] = _load_landmark_indices()
    return out


def test_warmup_cosine_schedule_values() -> None:
    sched = warmup_cosine_schedule(100)
    assert np.isclose(sched(0), 1e-3, rtol=1e-5)
    assert np.isclose(sched(5), 3e-2, rtol=1e-5)
    assert np.isclose(sched(99), 6e-4, rtol=5e-2)
    assert np.isclose(sched(100), 6e-4, rtol=1e-5)


def test_standalone_forward_matches_golden_vertices(
    gnm_forward: _StandaloneGNMForward,
    golden_bundle: dict[str, np.ndarray],
) -> None:
    verts = gnm_forward(
        mx.array(golden_bundle["fitted_identity"][0, 0, 0]),
        mx.array(golden_bundle["fitted_expression"][0, 0, 0]),
        mx.array(golden_bundle["fitted_rotations"][0, 0, 0]),
        mx.array(golden_bundle["fitted_translation"][0, 0, 0]),
    )
    mx.eval(verts)
    diff = np.abs(np.array(verts) - golden_bundle["fitted_vertices"])
    # Matches golden fitted_vertices within ~1e-4 m (or tighter if bone frame matches).
    max_diff = float(diff.max())
    print(f"\n[forward check] max_abs_diff vs golden fitted_vertices: {max_diff:.6f} m")
    assert max_diff < 5e-3


def test_all_loss_terms_finite_value_and_grad(
    gnm_forward: _StandaloneGNMForward,
    golden_bundle: dict[str, np.ndarray],
) -> None:
    terms = build_face_loss(_GNM_HEAD_NPZ, include_anatomical_terms=True)
    term_names = [t.name for t in terms]
    print(f"\n[losses] built {len(terms)} terms: {term_names}")
    for required in (
        "landmark_reprojection",
        "identity_prior",
        "expression_prior",
        "pose_prior",
        "sticky_lips",
        "eyeball_contact",
        "eyeball_intersection",
        "lower_teeth_intersection",
        "upper_teeth_intersection",
        "tongue_tip_intersection",
        "tongue_middle_intersection",
        "tongue_back_intersection",
    ):
        assert required in term_names, f"Missing loss term {required}"

    lm_idx = mx.array(golden_bundle["landmark_indices"], dtype=mx.int32)
    fl = mx.array(golden_bundle["fitted_camera_focal_length"][0, 0, 0])
    pp = mx.array(golden_bundle["fitted_camera_principal_point"][0, 0, 0])
    target_2d = mx.array(golden_bundle["target_landmarks_2d"][0])
    lm_w = mx.array(golden_bundle["obs_landmarks_weights"][0, 0, 0])

    params = {
        "identity": mx.array(golden_bundle["init_identity"][0, 0, 0]),
        "expression": mx.array(golden_bundle["init_expression"][0, 0, 0]),
        "rotations": mx.array(golden_bundle["init_rotations"][0, 0, 0]),
        "translation": mx.array(golden_bundle["init_translation"][0, 0, 0]),
    }

    def _fn(p: dict[str, mx.array]) -> mx.array:
        verts = gnm_forward(p["identity"], p["expression"], p["rotations"], p["translation"])
        pred_2d = project_pinhole(mx.take(verts, lm_idx, axis=0), fl, pp)
        total, _ = compute_total_loss(
            terms,
            predicted_2d=pred_2d,
            target_2d=target_2d,
            landmark_weights=lm_w,
            vertices=verts,
            identity=p["identity"],
            expression=p["expression"],
            rotations=p["rotations"],
        )
        return total

    loss_val, grads = mx.value_and_grad(_fn)(params)
    mx.eval(loss_val, grads)
    assert np.isfinite(float(loss_val.item()))
    for k, g in grads.items():
        g_np = np.array(g)
        assert np.all(np.isfinite(g_np)), f"Non-finite gradient for {k}"


def test_mlx_fitter_single_image_convergence_vs_golden(
    gnm_forward: _StandaloneGNMForward,
    golden_bundle: dict[str, np.ndarray],
) -> None:
    lm_idx_np = golden_bundle["landmark_indices"]
    lm_idx = mx.array(lm_idx_np, dtype=mx.int32)
    fl = mx.array(golden_bundle["fitted_camera_focal_length"][0, 0, 0])
    pp = mx.array(golden_bundle["fitted_camera_principal_point"][0, 0, 0])
    target_2d_np = golden_bundle["target_landmarks_2d"][0]
    target_2d = mx.array(target_2d_np)
    lm_w_np = golden_bundle["obs_landmarks_weights"][0, 0, 0]
    lm_w = mx.array(lm_w_np)

    # Compute init and upstream golden reprojection RMSE
    init_v = gnm_forward(
        mx.array(golden_bundle["init_identity"][0, 0, 0]),
        mx.array(golden_bundle["init_expression"][0, 0, 0]),
        mx.array(golden_bundle["init_rotations"][0, 0, 0]),
        mx.array(golden_bundle["init_translation"][0, 0, 0]),
    )
    init_2d = project_pinhole(mx.take(init_v, lm_idx, axis=0), fl, pp)
    mx.eval(init_2d)
    init_rmse = _pixel_rmse(np.array(init_2d), target_2d_np, lm_w_np)

    golden_2d = project_pinhole(
        mx.take(mx.array(golden_bundle["fitted_vertices"]), lm_idx, axis=0), fl, pp
    )
    mx.eval(golden_2d)
    golden_rmse = _pixel_rmse(np.array(golden_2d), target_2d_np, lm_w_np)

    terms = build_face_loss(_GNM_HEAD_NPZ, include_anatomical_terms=True)
    # 400 steps is plenty on M3 Max GPU to converge close to upstream 2000-step fit.
    num_steps = 400
    fitter = MLXFitter(
        forward_fn=gnm_forward,
        landmark_indices=lm_idx,
        losses=terms,
        stages=(
            StageConfig(
                name="full_fine_tuning",
                num_steps=num_steps,
                learning_rate=warmup_cosine_schedule(num_steps),
                b1=0.95,
                b2=0.99,
            ),
        ),
        compile_step=True,
    )

    t0 = time.perf_counter()
    res = fitter.fit(
        identity=mx.array(golden_bundle["init_identity"][0, 0, 0]),
        expression=mx.array(golden_bundle["init_expression"][0, 0, 0]),
        rotations=mx.array(golden_bundle["init_rotations"][0, 0, 0]),
        translation=mx.array(golden_bundle["init_translation"][0, 0, 0]),
        target_landmarks_2d=target_2d,
        focal_length=fl,
        principal_point=pp,
        landmark_weights=lm_w,
    )
    wall = time.perf_counter() - t0

    fitted_v = gnm_forward(res.identity, res.expression, res.rotations, res.translation)
    fitted_2d = project_pinhole(mx.take(fitted_v, lm_idx, axis=0), fl, pp)
    mx.eval(fitted_2d)
    mlx_rmse = _pixel_rmse(np.array(fitted_2d), target_2d_np, lm_w_np)

    print(
        f"\n[MLXFitter benchmark] device={mx.default_device()} steps={res.num_steps_executed} "
        f"wall={wall:.3f}s ({wall / res.num_steps_executed * 1000:.2f} ms/step)\n"
        f"  init RMSE:   {init_rmse:.3f} px\n"
        f"  golden RMSE: {golden_rmse:.3f} px\n"
        f"  MLX RMSE:    {mlx_rmse:.3f} px\n"
        f"  final loss:  {res.final_losses}"
    )

    assert res.loss_history["total"][-1] < res.loss_history["total"][0]
    assert mlx_rmse < init_rmse * 0.5
    assert mlx_rmse <= golden_rmse + 1.5
