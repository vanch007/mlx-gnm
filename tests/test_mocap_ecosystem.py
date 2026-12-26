"""Tests for the Pure-MLX GNM Body Ecosystem: 61-dim bone scales, correspondence, retargeting & 5-layer editor."""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_gnm.mocap import (
    DEFAULT_CORRESPONDENCE_PATH,
    GNMBodyMotionAsset,
    MHRToGNMCorrespondence,
    fit_mhr_sequence_to_gnm_body,
    gnm_world_to_mhr,
    mhr_to_gnm_world,
    project_gnm_head_identity_to_body,
    zero_phase_one_euro,
)
from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame


FORBIDDEN_MODULES = ("tensorflow", "jax", "torch", "ai_edge_litert", "litert")


def test_zero_forbidden_runtime_imports() -> None:
    loaded = set(sys.modules.keys())
    for forbidden in FORBIDDEN_MODULES:
        assert forbidden not in loaded, f"Forbidden runtime dependency imported: {forbidden}"


def test_61_dim_bone_scale_api() -> None:
    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    slices = body.identity_region_slices()
    assert len(slices["skel"]) == 61
    assert len(slices["body"]) == 100
    assert len(slices["face"]) == 100
    assert len(slices["teeth"]) == 80
    assert len(slices["hand"]) == 8
    assert len(slices["eyes"]) == 3

    stds = body.bone_scale_std()
    assert stds.shape == (61,)
    assert np.all(stds > 0.0) and np.all(stds < 0.2)

    z = np.zeros((61,), dtype=np.float32)
    z[0] = 1.5
    c = np.asarray(body.sample_skeletal_identity(z))
    assert c.shape == (61,)
    assert np.linalg.norm(c) > 0.05

    base_id = np.zeros((body.identity_dim,), dtype=np.float32)
    taller_id = body.edit_bone_scales(base_id, {"legs": 0.20, "spine": 0.05})
    v_base = np.asarray(body(identity=mx.array(base_id)))
    v_tall = np.asarray(body(identity=mx.array(taller_id)))
    h_base = float(v_base[:, 1].max() - v_base[:, 1].min())
    h_tall = float(v_tall[:, 1].max() - v_tall[:, 1].min())
    assert h_tall > h_base + 0.12, f"Expected taller body (+12cm+), got {h_base:.3f} -> {h_tall:.3f}"

    with pytest.raises(KeyError):
        body.edit_bone_scales(base_id, {"nonexistent_bone": 0.1})


def test_correspondence_artifact_and_involution() -> None:
    assert DEFAULT_CORRESPONDENCE_PATH.exists(), "Prebuilt MHR->GNM correspondence missing"
    corr = MHRToGNMCorrespondence.load()
    assert corr.gnm_vertex_indices.shape[0] > 28000
    assert corr.rest_median_mm < 5.0
    assert np.allclose(corr.bary_weights.sum(axis=-1), 1.0, atol=1e-5)
    assert np.all(corr.bary_weights >= -1e-6)

    pts = np.random.default_rng(0).normal(size=(10, 3)).astype(np.float32)
    np.testing.assert_allclose(gnm_world_to_mhr(mhr_to_gnm_world(pts)), pts, atol=1e-6)


def test_motion_asset_roundtrip_and_decoupled_editing(tmp_path: Path) -> None:
    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    T = 4
    asset = GNMBodyMotionAsset(
        skeleton_pca_z=np.zeros((61,), dtype=np.float32),
        skeleton_scales=np.zeros((61,), dtype=np.float32),
        surface_identity=np.zeros((291,), dtype=np.float32),
        expression=np.zeros((T, 383), dtype=np.float32),
        rotations=np.zeros((T, 64, 3), dtype=np.float32),
        translation=np.zeros((T, 3), dtype=np.float32),
        fps=30.0,
        camera_meta={"width": 576, "height": 1024},
        camera_frame_shifts=np.ones((T, 3), dtype=np.float32) * 0.1,
    )
    saved = asset.save(tmp_path / "test_motion.npz")
    loaded = GNMBodyMotionAsset.load(saved)
    assert loaded.num_frames == T
    assert loaded.camera_frame_shifts is not None
    np.testing.assert_allclose(loaded.camera_frame_shifts, asset.camera_frame_shifts)

    # Decoupled bone-scale edit MUST NOT mutate pose rotations, translation, or expressions
    edited = loaded.with_bone_scales(body, {"legs": 0.18, "shoulders": -0.10})
    np.testing.assert_allclose(edited.rotations, loaded.rotations)
    np.testing.assert_allclose(edited.translation, loaded.translation)
    np.testing.assert_allclose(edited.expression, loaded.expression)
    assert not np.allclose(edited.skeleton_scales, loaded.skeleton_scales)

    v_orig = loaded.evaluate_vertices(body=body)
    v_edit = edited.evaluate_vertices(body=body)
    assert v_orig.shape == (T, body.num_vertices, 3)
    assert float(v_edit[0, :, 1].max() - v_edit[0, :, 1].min()) > float(v_orig[0, :, 1].max() - v_orig[0, :, 1].min()) + 0.10


def test_retarget_synthetic_rest_pose_sequence() -> None:
    rest_npz = Path(__file__).resolve().parents[1] / "artifacts" / "mhr_rest_pose.npz"
    if not rest_npz.exists():
        pytest.skip("mhr_rest_pose.npz not present")
    v_rest = np.load(rest_npz)["vertices"].astype(np.float32)
    # Build tiny 3-frame sequence with slight translation shift in OpenCV MHR coords
    seq = np.stack([v_rest, v_rest + np.array([0.02, 0.0, 0.0], np.float32), v_rest + np.array([0.04, 0.0, 0.0], np.float32)])
    res = fit_mhr_sequence_to_gnm_body(
        seq,
        n_fit_verts=2048,
        stage_a_steps_pose=60,
        stage_a_steps_joint=60,
        stage_b_init_steps=40,
        stage_b_track_steps=16,
    )
    assert res.rotations.shape == (3, 64, 3)
    assert res.skeleton_scales.shape == (61,)
    assert res.metrics["vertex_err_all_median_mm"] < 15.0
    assert np.all(np.isfinite(zero_phase_one_euro(res.translation)))


def test_gnm_head_to_body_face_identity_projection() -> None:
    head = GNMShapeMLX.from_default_head()
    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    rng = np.random.default_rng(123)
    h_id = (rng.normal(size=(head.identity_dim,)) * 0.5).astype(np.float32)
    b_id, stats = project_gnm_head_identity_to_body(h_id, head, body)
    assert b_id.shape == (body.identity_dim,)
    assert np.all(np.isfinite(b_id))
    h_sl, b_sl = head.identity_region_slices(), body.identity_region_slices()
    np.testing.assert_allclose(b_id[b_sl["teeth"]], h_id[h_sl["teeth"]], atol=1e-6)
    np.testing.assert_allclose(b_id[b_sl["eyes"]], h_id[h_sl["eyes"]], atol=1e-6)
    assert stats["face_id_norm"] > 0.5
