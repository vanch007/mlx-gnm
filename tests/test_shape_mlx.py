"""Verification tests for pure-MLX GNMShapeMLX against golden outputs and gnm_jax."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import mlx.core as mx
import numpy as np
import pytest

from mlx_gnm.shape import (
    DeformationRigMLX,
    GNMLandmarksType,
    GNMShapeMLX,
    JointRotationFrame,
    apply_linear_blend_skinning_with_transforms,
    axis_angle_to_rotation_matrix,
    deformation_joint_transforms_world,
    joint_transforms_world,
    load_landmarks,
    rotation_matrix_to_axis_angles,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GNM_HEAD_NPZ = Path(os.path.expanduser("~/.cache/gnm/models/v4_0/gnm_head.npz"))
GOLDEN_GMR = REPO_ROOT / "golden" / "gmr_vit_large.npz"
GOLDEN_FITTER = REPO_ROOT / "golden" / "fitter_result.npz"
REF_PYTHON = REPO_ROOT / ".venv-ref" / "bin" / "python"


@pytest.fixture(scope="module")
def gnm_model() -> GNMShapeMLX:
    return GNMShapeMLX.from_npz(GNM_HEAD_NPZ)


def test_zero_forbidden_dependencies():
    forbidden = {"jax", "jaxlib", "tensorflow", "tf", "torch", "litert", "ai_edge_litert"}
    shape_dir = REPO_ROOT / "mlx_gnm" / "shape"
    for py_file in shape_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"{py_file} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"{py_file} imports from {node.module}"
    for mod in forbidden:
        assert mod not in sys.modules, f"Forbidden module {mod} was loaded"


def test_matches_golden_gmr_vit_large(gnm_model: GNMShapeMLX):
    data = np.load(GOLDEN_GMR)
    identity = mx.array(data["identity"][0])
    expression = mx.array(data["expression"][0])
    rotations = mx.array(data["rotations"][0])
    translation = mx.array(data["translation"][0])
    expected = data["vertices"]

    verts = gnm_model(identity, expression, rotations, translation)
    mx.eval(verts)
    verts_np = np.asarray(verts)

    assert verts_np.shape == (17821, 3)
    max_diff = float(np.max(np.abs(verts_np - expected)))
    assert max_diff < 1e-5, f"gmr_vit_large max_abs_diff={max_diff:.3e}"


def test_matches_golden_fitter_result(gnm_model: GNMShapeMLX):
    data = np.load(GOLDEN_FITTER)
    identity = mx.array(data["fitted_identity"].reshape(-1))
    expression = mx.array(data["fitted_expression"].reshape(-1))
    rotations = mx.array(data["fitted_rotations"].reshape(gnm_model.num_joints, 3))
    translation = mx.array(data["fitted_translation"].reshape(3))
    expected = data["fitted_vertices"]

    verts = gnm_model(identity, expression, rotations, translation)
    mx.eval(verts)
    verts_np = np.asarray(verts)

    assert verts_np.shape == (17821, 3)
    max_diff = float(np.max(np.abs(verts_np - expected)))
    assert max_diff < 1e-5, f"fitter_result max_abs_diff={max_diff:.3e}"


def _run_gnm_jax_reference(params_path: Path, out_path: Path) -> None:
    script = f"""
import numpy as np
import jax.numpy as jnp
from gnm.shape import gnm_jax, gnm_deformation_rig, gnm_common, gnm_landmarks

gnm = gnm_jax.GNM.from_custom_file({str(GNM_HEAD_NPZ)!r})
p = np.load({str(params_path)!r})
identity = jnp.asarray(p["identity"])
expression = jnp.asarray(p["expression"])
rotations = jnp.asarray(p["rotations"])
translation = jnp.asarray(p["translation"])
orientations = jnp.asarray(p["bone_orientations"])

verts, lms68 = gnm.vertices_and_landmarks(
    gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68,
    identity, expression, rotations, translation,
)
joints = gnm.joint_positions_bind_pose(identity)
j_tfs = gnm.joint_transforms_world(joints, rotations, translation)
normals = gnm.compute_vertex_normals(verts)

# Bone-aligned frame check with non-identity SO(3) orientations
gnm.bone_aligned_template_joint_orientations = orientations
gnm.rotation_frame = gnm_jax.JointRotationFrame.BONE_ALIGNED
verts_bone = gnm(identity, expression, rotations, translation)
j_tfs_bone = gnm.get_posed_joint_transforms(identity, rotations, translation)
rot_world_from_bone = gnm.bone_aligned_to_world_aligned_rotations(rotations)

# Deformation rig with helper joint + twist driver check
num_j = gnm.num_joints
num_v = gnm.num_vertices
w = np.asarray(gnm.skinning_weights)
helper_w = np.zeros((num_j + 1, num_v), dtype=np.float32)
helper_w[:num_j] = w * 0.8
helper_w[num_j] = w[1] * 0.2
rig = gnm_deformation_rig.DeformationRig(
    joint_names=tuple(gnm.joint_names) + ("helper_head",),
    skinning_weights=jnp.asarray(helper_w),
    control_joint_indices=np.array([0, 1, 2, 3, 1], dtype=np.int32),
    twist_driver_indices=np.array([-1, 1, -1, -1, 1], dtype=np.int32),
    twist_fractions=np.array([0.0, 0.5, 0.0, 0.0, 0.5], dtype=np.float32),
)
gnm.rotation_frame = gnm_jax.JointRotationFrame.WORLD_ALIGNED
gnm.set_deformation_rig(rig)
verts_rig = gnm(identity, expression, rotations, translation)

np.savez(
    {str(out_path)!r},
    vertices=np.asarray(verts),
    landmarks_68=np.asarray(lms68),
    joints=np.asarray(joints),
    joint_transforms=np.asarray(j_tfs),
    normals=np.asarray(normals),
    vertices_bone=np.asarray(verts_bone),
    joint_transforms_bone=np.asarray(j_tfs_bone),
    rot_world_from_bone=np.asarray(rot_world_from_bone),
    vertices_rig=np.asarray(verts_rig),
    helper_weights=helper_w,
)
"""
    env = os.environ.copy()
    env.setdefault("JAX_PLATFORMS", "cpu")
    res = subprocess.run(
        [str(REF_PYTHON), "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"gnm_jax reference failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )


def test_parity_16_random_params_vs_gnm_jax(gnm_model: GNMShapeMLX):
    assert REF_PYTHON.exists(), f"Missing reference venv python at {REF_PYTHON}"
    rng = np.random.default_rng(42)
    batch = 16
    j_count = gnm_model.num_joints

    identity_np = rng.normal(0.0, 1.0, size=(batch, gnm_model.identity_dim)).astype(np.float32)
    expression_np = rng.normal(0.0, 0.5, size=(batch, gnm_model.expression_dim)).astype(np.float32)
    rotations_np = rng.uniform(-0.3, 0.3, size=(batch, j_count, 3)).astype(np.float32)
    translation_np = rng.uniform(-0.1, 0.1, size=(batch, 3)).astype(np.float32)

    # Random SO(3) bone orientations for BONE_ALIGNED testing.
    bone_orient_np = np.zeros((j_count, 3, 3), dtype=np.float32)
    for j in range(j_count):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        bone_orient_np[j] = q.astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        params_path = Path(tmp) / "params.npz"
        ref_path = Path(tmp) / "ref.npz"
        np.savez(
            params_path,
            identity=identity_np,
            expression=expression_np,
            rotations=rotations_np,
            translation=translation_np,
            bone_orientations=bone_orient_np,
        )
        _run_gnm_jax_reference(params_path, ref_path)
        ref = np.load(ref_path)

    identity = mx.array(identity_np)
    expression = mx.array(expression_np)
    rotations = mx.array(rotations_np)
    translation = mx.array(translation_np)

    # 1. Standard WORLD_ALIGNED forward + joints + landmarks + normals
    verts, lms68 = gnm_model.vertices_and_landmarks(
        GNMLandmarksType.HEAD_SPARSE_68, identity, expression, rotations, translation
    )
    joints = gnm_model.joint_positions_bind_pose(identity)
    j_tfs = gnm_model.joint_transforms_world(joints, rotations, translation)
    normals = gnm_model.compute_vertex_normals(verts)
    normals_from_ref = gnm_model.compute_vertex_normals(mx.array(ref["vertices"]))
    mx.eval(verts, lms68, joints, j_tfs, normals, normals_from_ref)

    v_diff = float(np.max(np.abs(np.asarray(verts) - ref["vertices"])))
    l_diff = float(np.max(np.abs(np.asarray(lms68) - ref["landmarks_68"])))
    j_diff = float(np.max(np.abs(np.asarray(joints) - ref["joints"])))
    jt_diff = float(np.max(np.abs(np.asarray(j_tfs) - ref["joint_transforms"])))
    n_diff_ref = float(np.max(np.abs(np.asarray(normals_from_ref) - ref["normals"])))
    n_diff_e2e = np.abs(np.asarray(normals) - ref["normals"])

    assert v_diff < 1e-5, f"vertices max_abs_diff={v_diff:.3e}"
    assert l_diff < 1e-5, f"landmarks_68 max_abs_diff={l_diff:.3e}"
    assert j_diff < 1e-5, f"joints max_abs_diff={j_diff:.3e}"
    assert jt_diff < 1e-5, f"joint_transforms max_abs_diff={jt_diff:.3e}"
    assert n_diff_ref < 1e-5, f"normals(ref_v) max_abs_diff={n_diff_ref:.3e}"
    assert float(np.median(n_diff_e2e)) < 1e-5, (
        f"normals median diff={float(np.median(n_diff_e2e)):.3e}"
    )
    assert float(np.max(n_diff_e2e)) < 1e-3, (
        f"normals e2e max_abs_diff={float(np.max(n_diff_e2e)):.3e}"
    )

    # 2. BONE_ALIGNED mode & round-trip
    orig_orient = gnm_model.bone_aligned_template_joint_orientations
    orig_frame = gnm_model.rotation_frame
    try:
        gnm_model.bone_aligned_template_joint_orientations = mx.array(bone_orient_np)
        gnm_model.rotation_frame = JointRotationFrame.BONE_ALIGNED
        verts_bone = gnm_model(identity, expression, rotations, translation)
        jt_bone = gnm_model.get_posed_joint_transforms(identity, rotations, translation)
        rot_world = gnm_model.bone_aligned_to_world_aligned_rotations(rotations)
        rot_roundtrip = gnm_model.world_aligned_to_bone_aligned_rotations(rot_world)
        mx.eval(verts_bone, jt_bone, rot_world, rot_roundtrip)

        assert float(np.max(np.abs(np.asarray(verts_bone) - ref["vertices_bone"]))) < 1e-5
        assert float(np.max(np.abs(np.asarray(jt_bone) - ref["joint_transforms_bone"]))) < 1e-5
        assert float(np.max(np.abs(np.asarray(rot_world) - ref["rot_world_from_bone"]))) < 1e-5
        assert float(np.max(np.abs(np.asarray(rot_roundtrip) - rotations_np))) < 1e-5

        # 3. Optional deformation_rig with helper joint + twist driver
        gnm_model.rotation_frame = JointRotationFrame.WORLD_ALIGNED
        rig = DeformationRigMLX(
            joint_names=tuple(gnm_model.joint_names) + ("helper_head",),
            skinning_weights=mx.array(ref["helper_weights"]),
            control_joint_indices=np.array([0, 1, 2, 3, 1], dtype=np.int32),
            twist_driver_indices=np.array([-1, 1, -1, -1, 1], dtype=np.int32),
            twist_fractions=np.array([0.0, 0.5, 0.0, 0.0, 0.5], dtype=np.float32),
        )
        gnm_model.deformation_rig = rig
        verts_rig = gnm_model(identity, expression, rotations, translation)
        mx.eval(verts_rig)
        rig_diff = float(np.max(np.abs(np.asarray(verts_rig) - ref["vertices_rig"])))
        assert rig_diff < 1e-5, f"deformation_rig max_abs_diff={rig_diff:.3e}"
    finally:
        gnm_model.bone_aligned_template_joint_orientations = orig_orient
        gnm_model.rotation_frame = orig_frame
        gnm_model.deformation_rig = None


def test_dense_landmark_extraction_and_rotation_roundtrip(gnm_model: GNMShapeMLX):
    rng = np.random.default_rng(7)
    verts = gnm_model()
    dense_idx = rng.integers(0, gnm_model.num_vertices, size=(729, 3), dtype=np.int32)
    dense_w = rng.random((729, 3), dtype=np.float32)
    dense_w /= dense_w.sum(axis=-1, keepdims=True)
    _, lms_dense = gnm_model.vertices_and_landmarks(indices=dense_idx, weights=dense_w)
    mx.eval(verts, lms_dense)
    expected_dense = np.sum(np.asarray(verts)[dense_idx] * dense_w[..., None], axis=-2)
    assert np.max(np.abs(np.asarray(lms_dense) - expected_dense)) < 1e-6

    rot = mx.array(rng.uniform(-0.8, 0.8, size=(16, 4, 3)).astype(np.float32))
    mat = axis_angle_to_rotation_matrix(rot)
    rot_rt = rotation_matrix_to_axis_angles(mat)
    mx.eval(rot_rt)
    assert float(np.max(np.abs(np.asarray(rot_rt) - np.asarray(rot)))) < 1e-5


def test_autodiff_gradients_finite(gnm_model: GNMShapeMLX):
    def loss_fn(identity, expression, rotations, translation):
        v = gnm_model(identity, expression, rotations, translation)
        return mx.mean(mx.square(v))

    id0 = mx.zeros((gnm_model.identity_dim,))
    ex0 = mx.zeros((gnm_model.expression_dim,))
    rot0 = mx.zeros((gnm_model.num_joints, 3))
    tr0 = mx.zeros((3,))
    grads = mx.grad(loss_fn, argnums=(0, 1, 2, 3))(id0, ex0, rot0, tr0)
    mx.eval(*grads)
    for g in grads:
        assert np.all(np.isfinite(np.asarray(g)))
