"""Parity tests for pure-MLX GNM Body (Preview) vs upstream gnm_jax."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

from mlx_gnm.shape.gnm_mlx import GNMShapeMLX, JointRotationFrame

ROOT = Path(__file__).resolve().parents[1]
BODY_NPZ = Path("~/.cache/gnm/models/v4_0/gnm_body.npz").expanduser()
REF_PYTHON = ROOT / ".venv-ref" / "bin" / "python"

pytestmark = pytest.mark.skipif(not BODY_NPZ.exists(), reason="gnm_body.npz not cached")


def _dump_jax_body_refs(tmp_path: Path, seed: int = 42, batch_size: int = 16) -> Path:
    out_npz = tmp_path / "jax_body_refs.npz"
    script = f"""
import jax
import jax.numpy as jnp
import numpy as np
from gnm.shape import gnm_jax

g = gnm_jax.GNM.from_remote(
    version=gnm_jax.GNMMajorVersion.V4,
    variant=gnm_jax.GNMVariant.BODY,
)
rng = np.random.default_rng({seed})
bs = {batch_size}
id_dim = int(g.identity_dim)
expr_dim = int(g.expression_dim)
j_dim = int(g.num_joints)
k_skel = int(g.skeletal_pca_mapping.shape[0])

# Mix correlated skeletal PCA samples + surface identity modes
identity = rng.normal(0.0, 0.35, size=(bs, id_dim)).astype(np.float32)
z_skel = rng.normal(0.0, 0.35, size=(bs, k_skel)).astype(np.float32)
identity[:, :k_skel] = z_skel @ np.asarray(g.skeletal_pca_mapping, dtype=np.float32)

expression = rng.normal(0.0, 0.35, size=(bs, expr_dim)).astype(np.float32)
rotations = rng.normal(0.0, 0.25, size=(bs, j_dim, 3)).astype(np.float32)
translation = rng.normal(0.0, 0.20, size=(bs, 3)).astype(np.float32)

# Include zero template at index 0
identity[0] = 0.0
expression[0] = 0.0
rotations[0] = 0.0
translation[0] = 0.0

verts = np.asarray(g(
    identity=jnp.asarray(identity),
    expression=jnp.asarray(expression),
    rotations=jnp.asarray(rotations),
    translation=jnp.asarray(translation),
))
joints = np.asarray(g.joint_positions_bind_pose(jnp.asarray(identity)))
tfs = np.asarray(g.get_posed_joint_transforms(
    jnp.asarray(identity),
    jnp.asarray(rotations),
    jnp.asarray(translation),
))
np.savez(
    {str(out_npz)!r},
    identity=identity,
    expression=expression,
    rotations=rotations,
    translation=translation,
    verts=verts,
    joints=joints,
    tfs=tfs,
    skeletal_pca_mapping=np.asarray(g.skeletal_pca_mapping),
)
"""
    subprocess.run([str(REF_PYTHON), "-c", script], check=True)
    return out_npz


def test_body_metadata_and_rig_loaded() -> None:
    model = GNMShapeMLX.from_default_body(BODY_NPZ)
    assert model.variant == "body"
    assert model.version == "4.0"
    assert model.num_vertices == 37105
    assert model.num_joints == 64
    assert model.identity_dim == 352
    assert model.expression_dim == 383
    assert model.triangles.shape == (74000, 3)
    assert model.rotation_frame is JointRotationFrame.BONE_ALIGNED
    assert model.pose_correctives_regressor is None
    assert model.deformation_rig is not None
    assert model.deformation_rig.num_deformation_joints == 88
    assert model.deformation_rig.num_control_joints == 64
    assert model.skeletal_pca_mapping is not None
    assert model.skeletal_pca_mapping.shape == (61, 61)


def test_body_parity_vs_gnm_jax_16_random(tmp_path: Path) -> None:
    if not REF_PYTHON.exists():
        pytest.skip(".venv-ref not present")
    ref_path = _dump_jax_body_refs(tmp_path, seed=42, batch_size=16)
    ref = np.load(ref_path)

    model = GNMShapeMLX.from_default_body(BODY_NPZ)
    identity = mx.array(ref["identity"])
    expression = mx.array(ref["expression"])
    rotations = mx.array(ref["rotations"])
    translation = mx.array(ref["translation"])

    verts = np.asarray(model(identity=identity, expression=expression, rotations=rotations, translation=translation))
    joints = np.asarray(model.joint_positions_bind_pose(identity))
    tfs = np.asarray(model.get_posed_joint_transforms(identity, rotations, translation))

    v_diff = float(np.max(np.abs(verts - ref["verts"])))
    j_diff = float(np.max(np.abs(joints - ref["joints"])))
    tf_diff = float(np.max(np.abs(tfs - ref["tfs"])))
    print(f"\n[GNM Body 16x parity vs gnm_jax] verts={v_diff:.3e} joints={j_diff:.3e} tfs={tf_diff:.3e}")

    assert np.all(np.isfinite(verts))
    assert v_diff < 1e-5
    assert j_diff < 1e-5
    assert tf_diff < 1e-5


def test_body_no_forbidden_imports() -> None:
    for mod in ("jax", "jaxlib", "tensorflow", "torch", "ai_edge_litert", "litert"):
        assert mod not in sys.modules
