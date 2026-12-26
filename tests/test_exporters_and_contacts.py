"""Tests for P1 Foot Contact Locking and P0 BVH / Skinned GLB / FBX Exporters."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from mlx_gnm.mocap import (
    GNMBodyMotionAsset,
    export_bvh,
    export_fbx,
    export_glb,
    lock_foot_contacts,
)
from mlx_gnm.mocap.exporters import _prepare_rig_arrays
from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame


def _make_synthetic_dance_asset(T: int = 24) -> GNMBodyMotionAsset:
    """Create a realistic standing sequence with deliberate artificial foot skate & vertical floor bobbing."""
    t = np.linspace(0.0, 2.0 * np.pi, T, dtype=np.float32)
    rots = np.zeros((T, 64, 3), dtype=np.float32)
    # Natural arm wave (upper body) + slight spine sway
    rots[:, 2, 2] = 0.08 * np.sin(t)
    rots[:, 9, 2] = 0.35 * np.sin(t)
    rots[:, 33, 2] = -0.35 * np.sin(t)
    # Deliberate horizontal foot skate (±3 cm) & vertical bobbing (±1.8 cm) on root translation
    trs = np.zeros((T, 3), dtype=np.float32)
    trs[:, 0] = 0.03 * np.sin(t * 2.0)
    trs[:, 1] = 0.018 * np.cos(t * 3.0)
    trs[:, 2] = 0.025 * np.cos(t * 2.0)
    return GNMBodyMotionAsset(
        skeleton_pca_z=np.zeros((61,), dtype=np.float32),
        skeleton_scales=np.zeros((61,), dtype=np.float32),
        surface_identity=np.zeros((291,), dtype=np.float32),
        expression=np.zeros((T, 383), dtype=np.float32),
        rotations=rots,
        translation=trs,
        fps=30.0,
    )


def _eval_bvh_fk(bvh_text: str, frame_idx: int) -> dict[str, np.ndarray]:
    """Minimal independent BVH parser + ZXY Forward Kinematics evaluator for exact parity testing."""
    lines = [ln.strip() for ln in bvh_text.splitlines() if ln.strip()]
    joints: list[dict] = []
    stack: list[int] = []
    in_end_site = False
    motion_start = -1
    for i, ln in enumerate(lines):
        if ln == "MOTION":
            motion_start = i
            break
        if ln.startswith("ROOT ") or ln.startswith("JOINT "):
            name = ln.split()[1]
            parent = stack[-1] if stack else -1
            joints.append({"name": name, "parent": parent, "offset": np.zeros(3), "channels": 0})
            stack.append(len(joints) - 1)
        elif ln.startswith("End Site"):
            in_end_site = True
        elif ln.startswith("OFFSET ") and not in_end_site:
            joints[stack[-1]]["offset"] = np.array([float(x) for x in ln.split()[1:4]], dtype=np.float64)
        elif ln.startswith("CHANNELS ") and not in_end_site:
            joints[stack[-1]]["channels"] = int(ln.split()[1])
        elif ln == "}":
            if in_end_site:
                in_end_site = False
            elif stack:
                stack.pop()

    frame_vals = [float(x) for x in lines[motion_start + 3 + frame_idx].split()]
    cursor = 0
    world_r: list[np.ndarray] = []
    world_p: list[np.ndarray] = []
    for j, info in enumerate(joints):
        if info["channels"] == 6:
            pos = np.array(frame_vals[cursor : cursor + 3], dtype=np.float64)
            eul = np.array(frame_vals[cursor + 3 : cursor + 6], dtype=np.float64)
            cursor += 6
            r_loc = Rotation.from_euler("ZXY", eul, degrees=True).as_matrix()
            world_r.append(r_loc)
            world_p.append(pos)
        else:
            eul = np.array(frame_vals[cursor : cursor + 3], dtype=np.float64)
            cursor += 3
            r_loc = Rotation.from_euler("ZXY", eul, degrees=True).as_matrix()
            p_idx = info["parent"]
            world_p.append(world_p[p_idx] + world_r[p_idx] @ info["offset"])
            world_r.append(world_r[p_idx] @ r_loc)
    return {joints[j]["name"]: world_p[j] for j in range(len(joints))}


def test_foot_contact_lock_reduces_skate_and_preserves_upper_body() -> None:
    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    asset = _make_synthetic_dance_asset(T=24)
    locked, rep = lock_foot_contacts(asset, body=body, vel_thresh_m_s=0.60, height_thresh_m=0.06, ik_steps=50)
    assert rep["applied"] is True
    assert rep["after"]["skate_mean_mm_s"] < rep["before"]["skate_mean_mm_s"] * 0.45
    assert rep["after"]["floor_pen_max_mm"] <= rep["before"]["floor_pen_max_mm"] + 1.0
    # Upper-body joints 0..55 (pelvis rot, spine, neck, head, arms, hands, fingers) MUST be bitwise identical
    np.testing.assert_array_equal(locked.rotations[:, :56, :], asset.rotations[:, :56, :])


def test_bvh_export_exact_fk_parity_with_edited_bone_scales(tmp_path: Path) -> None:
    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    base = _make_synthetic_dance_asset(T=8)
    # Apply 61-dim analytical bone-scale edit so we verify edited skeleton lengths bake into BVH!
    edited = base.with_bone_scales(body, {"legs": 0.20, "arms": 0.12})
    bvh_path = export_bvh(edited, tmp_path / "edited.bvh", body=body, scale=100.0)
    text = bvh_path.read_text(encoding="utf-8")
    assert "Frames: 8" in text

    # Compare parsed BVH FK world positions (converted cm -> m) against GNMShapeMLX exact FK!
    _, j_bind, _, rots, trs = _prepare_rig_arrays(edited, body, center_and_ground=True)
    tfs_ref = np.asarray(
        body.joint_transforms_world(
            mx.broadcast_to(mx.array(j_bind)[None, :, :], (8, body.num_joints, 3)),
            mx.array(rots),
            mx.array(trs),
        ),
        dtype=np.float64,
    )
    for fi in (0, 4, 7):
        bvh_pos = _eval_bvh_fk(text, fi)
        max_err_mm = max(
            float(np.linalg.norm(bvh_pos[name] / 100.0 - tfs_ref[fi, j, :3, 3]) * 1000.0)
            for j, name in enumerate(body.joint_names)
        )
        assert max_err_mm < 0.25, f"BVH FK mismatch on frame {fi}: {max_err_mm:.3f} mm"


def test_glb_export_valid_skinned_gltf2_and_trimesh_loadable(tmp_path: Path) -> None:
    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    asset = _make_synthetic_dance_asset(T=6).with_bone_scales(body, {"legs": 0.18})
    glb_path = export_glb(asset, tmp_path / "gnm_body.glb", body=body)
    raw = glb_path.read_bytes()
    magic, version, total_len = struct.unpack("<III", raw[:12])
    assert magic == 0x46546C67 and version == 2 and total_len == len(raw)

    json_len, json_type = struct.unpack("<II", raw[12:20])
    assert json_type == 0x4E4F534A
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    assert len(gltf["skins"]) == 1 and len(gltf["skins"][0]["joints"]) == 64
    assert len(gltf["animations"]) == 1 and len(gltf["animations"][0]["channels"]) == 65  # 1 root tr + 64 rots

    scene = trimesh.load(glb_path)
    assert len(scene.geometry) >= 1


def test_fbx_export_valid_binary_header(tmp_path: Path) -> None:
    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    asset = _make_synthetic_dance_asset(T=4)
    fbx_path = export_fbx(asset, tmp_path / "gnm_body.fbx", body=body, include_mesh=True)
    header = fbx_path.read_bytes()[:21]
    assert header == b"Kaydara FBX Binary  \x00"
    assert fbx_path.stat().st_size > 1_000_000
