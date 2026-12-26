"""Industry-standard 3D animation & rigged character exporters for GNM Body (`BVH`, `GLB`, `FBX`).

Every exporter bakes the asset's live **61-dim analytical bone scales** (and for GLB/FBX, the
**291-dim surface identity + 183-dim GNM Face**) directly into the exported rest skeleton &
skinned mesh so the edited proportions carry straight into Blender, UE5, Unity, Maya, and WebGL.
"""

from __future__ import annotations

import json
import struct
import subprocess
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
from scipy.spatial.transform import Rotation

from mlx_gnm.mocap.blender_render import find_blender_executable
from mlx_gnm.mocap.editor import GNMBodyMotionAsset
from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame

BLENDER_FBX_SCRIPT_PATH = Path(__file__).resolve().parent / "blender_export_fbx.py"


def _prepare_rig_arrays(
    asset: GNMBodyMotionAsset,
    body: GNMShapeMLX,
    *,
    center_and_ground: bool = True,
    extra_bind_delta: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute ground-planted bind vertices, bind joints, world-aligned rotations & root translations."""
    id_mx = mx.array(asset.identity, dtype=mx.float32)
    v_bind = np.asarray(body.vertex_positions_bind_pose(identity=id_mx), dtype=np.float32)  # (V, 3)
    if extra_bind_delta is not None:
        v_bind = v_bind + np.asarray(extra_bind_delta, dtype=np.float32)
    j_bind = np.asarray(body.joint_positions_bind_pose(identity=id_mx), dtype=np.float32)   # (64, 3)
    rots = asset.rotations.astype(np.float32).copy()       # (T, 64, 3) WORLD_ALIGNED axis-angle
    trs = asset.translation.astype(np.float32).copy()      # (T, 3)

    if body.rotation_frame is JointRotationFrame.BONE_ALIGNED:
        rots = np.asarray(body.bone_aligned_to_world_aligned_rotations(mx.array(rots)), dtype=np.float32)

    if center_and_ground:
        # Plant rest mesh feet at Y=0 and align motion floor/center cleanly to studio origin (0, 0, 0)
        rest_min_y = float(np.percentile(v_bind[:, 1], 0.3))
        v_bind[:, 1] -= rest_min_y
        j_bind[:, 1] -= rest_min_y

        # Evaluate posed root/feet on frame 0..T stride 4 to center XZ & plant floor cleanly
        sl = np.arange(0, asset.num_frames, max(1, asset.num_frames // 32))
        tfs = np.asarray(
            body.joint_transforms_world(
                mx.broadcast_to(mx.array(j_bind)[None, :, :], (len(sl), body.num_joints, 3)),
                mx.array(rots[sl]),
                mx.array(trs[sl]),
            ),
            dtype=np.float32,
        )
        jp = tfs[..., :3, 3]
        cx = float(np.median(jp[:, 0, 0]))
        cz = float(np.median(jp[:, 0, 2]))
        # Keep foot ankle elevation aligned to bind foot height
        bind_ankle_y = float(min(j_bind[58, 1], j_bind[62, 1]))
        posed_ankle_y = float(np.percentile(np.minimum(jp[:, 58, 1], jp[:, 62, 1]), 5.0))
        trs[:, 0] -= cx
        trs[:, 1] += bind_ankle_y - posed_ankle_y
        trs[:, 2] -= cz

    # Compute child-list hierarchy from parent indices
    offsets = np.zeros_like(j_bind)
    offsets[0] = j_bind[0]
    for j in range(1, body.num_joints):
        offsets[j] = j_bind[j] - j_bind[int(body.joint_parent_indices[j])]
    return v_bind, j_bind, offsets, rots, trs


def export_bvh(
    asset: GNMBodyMotionAsset,
    out_path: str | Path,
    body: GNMShapeMLX | None = None,
    *,
    scale: float = 100.0,
    center_and_ground: bool = True,
) -> Path:
    """Export 64-joint GNM Body skeleton (with edited 61-dim bone lengths) to standard `.bvh`.

    Args:
        scale: Unit scale factor (`100.0` converts meters -> centimeters, standard for BVH/Maya/Blender).
    """
    if body is None:
        body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame(asset.rotation_frame))

    _, j_bind, offsets, rots, trs = _prepare_rig_arrays(asset, body, center_and_ground=center_and_ground)
    T = asset.num_frames
    J = body.num_joints
    parents = list(body.joint_parent_indices)
    names = list(body.joint_names)

    children: list[list[int]] = [[] for _ in range(J)]
    for j in range(1, J):
        children[parents[j]].append(j)

    # Preorder DFS traversal order matching BVH hierarchy & motion columns
    dfs_order: list[int] = []
    lines: list[str] = ["HIERARCHY"]

    def _emit_joint(j: int, depth: int) -> None:
        dfs_order.append(j)
        ind = "  " * depth
        kind = "ROOT" if j == 0 else "JOINT"
        lines.append(f"{ind}{kind} {names[j]}")
        lines.append(f"{ind}{{")
        off = offsets[j] * scale
        lines.append(f"{ind}  OFFSET {off[0]:.6f} {off[1]:.6f} {off[2]:.6f}")
        if j == 0:
            lines.append(f"{ind}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation")
        else:
            lines.append(f"{ind}  CHANNELS 3 Zrotation Xrotation Yrotation")
        if children[j]:
            for c in children[j]:
                _emit_joint(c, depth + 1)
        else:
            # Tiny end-site extending 3 cm along parent->joint direction for clean DCC bone visualization
            bone_dir = offsets[j]
            n = float(np.linalg.norm(bone_dir))
            tip = (bone_dir / n * 0.03 * scale) if n > 1e-5 else np.array([0.0, 0.03 * scale, 0.0])
            lines.append(f"{ind}  End Site")
            lines.append(f"{ind}  {{")
            lines.append(f"{ind}    OFFSET {tip[0]:.6f} {tip[1]:.6f} {tip[2]:.6f}")
            lines.append(f"{ind}  }}")
        lines.append(f"{ind}}}")

    _emit_joint(0, 0)

    # Convert all `(T, J, 3)` axis-angles -> intrinsic ZXY Euler degrees (exact BVH Zrotation Xrotation Yrotation!)
    eulers_deg = (
        Rotation.from_rotvec(rots.reshape(-1, 3))
        .as_euler("ZXY", degrees=True)
        .reshape(T, J, 3)
    )
    root_pos = (j_bind[0:1, :] + trs) * scale  # (T, 3)

    lines.append("MOTION")
    lines.append(f"Frames: {T}")
    lines.append(f"Frame Time: {1.0 / max(float(asset.fps), 1e-3):.6f}")
    for f in range(T):
        vals = [f"{root_pos[f, 0]:.5f}", f"{root_pos[f, 1]:.5f}", f"{root_pos[f, 2]:.5f}"]
        for j in dfs_order:
            e = eulers_deg[f, j]
            vals.extend((f"{e[0]:.4f}", f"{e[1]:.4f}", f"{e[2]:.4f}"))
        lines.append(" ".join(vals))

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _srgb_to_lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def export_glb(
    asset: GNMBodyMotionAsset,
    out_path: str | Path,
    body: GNMShapeMLX | None = None,
    *,
    skin_rgb: tuple[float, float, float] = (0.133, 0.635, 0.859),
    center_and_ground: bool = True,
    extra_bind_delta: np.ndarray | None = None,
    joint_name_override: dict[str, str] | None = None,
    minimal_mesh: bool = False,
) -> Path:
    """Export a self-contained, rigged, skinned, animated glTF 2.0 binary (`.glb`) for GNM Body.

    Includes:
      - Edited rest mesh (`37,105` verts with 61-dim bone scales + 291-dim surface + 183-dim GNM Face),
        or a 1-triangle placeholder mesh when `minimal_mesh=True` (for lightweight Humanoit/UE5 motion transfer).
      - Smooth vertex normals & semantic vertex colors (cyan/clay skin + white eyeballs + dark pupils)
      - 64-joint skeletal Skin (`JOINTS_0` uint16 + top-4 normalized `WEIGHTS_0` + exact `inverseBindMatrices`)
      - Full `T`-frame `30 fps` AnimationClip (quaternions for all 64 joints + root translation)
    """
    if body is None:
        body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame(asset.rotation_frame))

    v_bind, j_bind, offsets, rots, trs = _prepare_rig_arrays(
        asset, body, center_and_ground=center_and_ground, extra_bind_delta=extra_bind_delta
    )
    T = asset.num_frames
    J = body.num_joints
    parents = list(body.joint_parent_indices)
    names = [
        joint_name_override.get(n, n) if joint_name_override else n
        for n in body.joint_names
    ]

    if minimal_mesh:
        # 1 tiny triangle bound to joint 0 keeps all 64 glTF nodes instantiated as THREE.Bone (~0.6 MB total!)
        v_bind = np.array(
            [[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [0.0, 0.001, 0.0]],
            dtype=np.float32,
        )
        tris = np.array([[0, 1, 2]], dtype=np.uint32)
        normals = np.array([[0.0, 0.0, 1.0]] * 3, dtype=np.float32)
        colors = np.array([[1.0, 1.0, 1.0]] * 3, dtype=np.float32)
        joints_0 = np.zeros((3, 4), dtype=np.uint16)
        weights_0 = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (3, 1))
    else:
        V = body.num_vertices
        # Clean exterior + eyes + teeth + sealed inner mouth triangles
        render_mask = (
            body.vertex_group_mask("skin_exterior")
            | body.vertex_group_mask("eyes")
            | body.vertex_group_mask("teeth")
            | body.vertex_group_mask("gums")
            | body.vertex_group_mask("tongue")
            | body.vertex_group_mask("mouth_sock")
            | body.vertex_group_mask("eye_sockets")
        )
        tris_all = np.asarray(body.triangles, dtype=np.uint32)
        tris = np.ascontiguousarray(tris_all[render_mask[tris_all].all(axis=1)], dtype=np.uint32)

        # Smooth vertex normals in bind pose
        normals = np.asarray(body.compute_vertex_normals(mx.array(v_bind)), dtype=np.float32)

        # Semantic linear RGB vertex colors (matches GNM Studio!)
        sr, sg, sb = (_srgb_to_lin(skin_rgb[0]), _srgb_to_lin(skin_rgb[1]), _srgb_to_lin(skin_rgb[2]))
        colors = np.tile(np.array([[sr, sg, sb]], dtype=np.float32), (V, 1))
        colors[body.vertex_group_mask("mouth_sock") | body.vertex_group_mask("gums") | body.vertex_group_mask("tongue")] = [0.08, 0.06, 0.07]
        colors[body.vertex_group_mask("teeth")] = [0.86, 0.82, 0.76]
        colors[body.vertex_group_mask("scleras")] = [0.90, 0.92, 0.96]
        colors[body.vertex_group_mask("irises")] = [0.05, 0.03, 0.02]
        colors[body.vertex_group_mask("pupils")] = [0.004, 0.004, 0.006]

        # Top-4 normalized skinning weights per vertex `(V, 4)`
        w_all = np.asarray(body.skinning_weights, dtype=np.float32).T  # (V, 64)
        top4_idx = np.argpartition(-w_all, 4, axis=1)[:, :4]
        rows = np.arange(V)[:, None]
        top4_w = np.maximum(w_all[rows, top4_idx], 0.0)
        # Sort descending per vertex for cleanest glTF determinism
        order = np.argsort(-top4_w, axis=1)
        joints_0 = top4_idx[rows, order].astype(np.uint16)
        weights_0 = top4_w[rows, order].astype(np.float32)
        w_sum = np.maximum(weights_0.sum(axis=1, keepdims=True), 1e-8)
        weights_0 = (weights_0 / w_sum).astype(np.float32)

    # Exact column-major 4x4 Inverse Bind Matrices: pure translation `Translate(-j_bind[j])`!
    ibms = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], J, axis=0)
    ibms[:, 0:3, 3] = -j_bind
    # glTF stores 4x4 matrices in column-major order (transpose last two axes before serializing!)
    ibms_col = np.ascontiguousarray(np.transpose(ibms, (0, 2, 1)), dtype=np.float32)

    # Animation keyframes: timestamps (T,), root translations (T, 3), and per-joint XYZW unit quaternions (J, T, 4)
    times = (np.arange(T, dtype=np.float32) / max(float(asset.fps), 1e-3)).astype(np.float32)
    root_trs = (j_bind[0:1, :] + trs).astype(np.float32)
    quats_all = (
        Rotation.from_rotvec(rots.reshape(-1, 3))
        .as_quat()  # scipy returns [x, y, z, w] — exact glTF 2.0 order!
        .reshape(T, J, 4)
        .astype(np.float32)
    )
    # Enforce hemisphere continuity across frames so slerp never takes the long 360° path
    for j in range(J):
        for f in range(1, T):
            if float(np.dot(quats_all[f, j], quats_all[f - 1, j])) < 0.0:
                quats_all[f, j] = -quats_all[f, j]

    # Pack binary buffer with strict 4-byte alignment
    buf_chunks: list[bytes] = []
    buffer_views: list[dict] = []
    accessors: list[dict] = []
    cur_offset = 0

    def add_accessor(
        arr: np.ndarray,
        comp_type: int,
        acc_type: str,
        *,
        target: int | None = None,
        with_minmax: bool = False,
    ) -> int:
        nonlocal cur_offset
        raw = np.ascontiguousarray(arr).tobytes()
        pad = (-len(raw)) % 4
        bv: dict = {"buffer": 0, "byteOffset": cur_offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        bv_idx = len(buffer_views)
        buffer_views.append(bv)
        buf_chunks.append(raw + b"\x00" * pad)
        cur_offset += len(raw) + pad

        acc: dict = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if with_minmax:
            flat = arr.reshape(arr.shape[0], -1)
            acc["min"] = [float(x) for x in flat.min(axis=0)]
            acc["max"] = [float(x) for x in flat.max(axis=0)]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    # glTF component types: 5123=UNSIGNED_SHORT, 5125=UNSIGNED_INT, 5126=FLOAT
    acc_idx = add_accessor(tris.reshape(-1), 5125, "SCALAR", target=34963)
    acc_pos = add_accessor(v_bind, 5126, "VEC3", target=34962, with_minmax=True)
    acc_nrm = add_accessor(normals, 5126, "VEC3", target=34962)
    acc_col = add_accessor(colors, 5126, "VEC3", target=34962)
    acc_jnt = add_accessor(joints_0, 5123, "VEC4", target=34962)
    acc_wgt = add_accessor(weights_0, 5126, "VEC4", target=34962)
    acc_ibm = add_accessor(ibms_col, 5126, "MAT4")
    acc_time = add_accessor(times, 5126, "SCALAR", with_minmax=True)
    acc_rtr = add_accessor(root_trs, 5126, "VEC3")

    # Nodes: 0..J-1 are the 64 skeleton joints; node J is the skinned mesh; node J+1 is root scene wrapper
    children_map: list[list[int]] = [[] for _ in range(J)]
    for j in range(1, J):
        children_map[parents[j]].append(j)

    nodes: list[dict] = []
    for j in range(J):
        nd: dict = {
            "name": names[j],
            "translation": [float(x) for x in offsets[j]],
            "rotation": [0.0, 0.0, 0.0, 1.0],
        }
        if children_map[j]:
            nd["children"] = children_map[j]
        nodes.append(nd)
    mesh_node_idx = J
    nodes.append({"name": "GNM_Body_Mesh", "mesh": 0, "skin": 0})
    root_node_idx = J + 1
    nodes.append({"name": "GNM_Body_Rig", "children": [0, mesh_node_idx]})

    # Animation samplers & channels
    samplers: list[dict] = []
    channels: list[dict] = []
    # Root translation channel
    samplers.append({"input": acc_time, "interpolation": "LINEAR", "output": acc_rtr})
    channels.append({"sampler": 0, "target": {"node": 0, "path": "translation"}})
    # 64 joint rotation channels
    for j in range(J):
        q_acc = add_accessor(quats_all[:, j, :], 5126, "VEC4")
        s_idx = len(samplers)
        samplers.append({"input": acc_time, "interpolation": "LINEAR", "output": q_acc})
        channels.append({"sampler": s_idx, "target": {"node": j, "path": "rotation"}})

    bin_blob = b"".join(buf_chunks)
    gltf = {
        "asset": {"version": "2.0", "generator": "mlx-gnm Pure-MLX GNM Body Ecosystem"},
        "scene": 0,
        "scenes": [{"name": "GNM_Body_Scene", "nodes": [root_node_idx]}],
        "nodes": nodes,
        "materials": [
            {
                "name": "GNM_Body_Material",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.04,
                    "roughnessFactor": 0.56,
                },
            }
        ],
        "meshes": [
            {
                "name": "GNM_Body",
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": acc_pos,
                            "NORMAL": acc_nrm,
                            "COLOR_0": acc_col,
                            "JOINTS_0": acc_jnt,
                            "WEIGHTS_0": acc_wgt,
                        },
                        "indices": acc_idx,
                        "material": 0,
                    }
                ],
            }
        ],
        "skins": [
            {
                "name": "GNM_Body_Skin",
                "inverseBindMatrices": acc_ibm,
                "skeleton": 0,
                "joints": list(range(J)),
            }
        ],
        "animations": [
            {
                "name": "GNM_Body_Motion",
                "channels": channels,
                "samplers": samplers,
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    json_bytes += b" " * json_pad
    bin_pad = (-len(bin_blob)) % 4
    bin_blob += b"\x00" * bin_pad

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    glb = b"".join(
        [
            struct.pack("<III", 0x46546C67, 2, total_len),  # magic 'glTF', version 2
            struct.pack("<II", len(json_bytes), 0x4E4F534A),  # JSON chunk
            json_bytes,
            struct.pack("<II", len(bin_blob), 0x004E4942),    # BIN chunk
            bin_blob,
        ]
    )
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(glb)
    return p


def export_fbx(
    asset: GNMBodyMotionAsset,
    out_path: str | Path,
    body: GNMShapeMLX | None = None,
    *,
    include_mesh: bool = True,
    center_and_ground: bool = True,
    extra_bind_delta: np.ndarray | None = None,
    blender_bin: str | None = None,
) -> Path:
    """Export production Binary `.fbx` (64-bone Armature + 37K skinned quad mesh + animation) via Blender."""
    if body is None:
        body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame(asset.rotation_frame))

    v_bind, j_bind, _, rots, trs = _prepare_rig_arrays(
        asset, body, center_and_ground=center_and_ground, extra_bind_delta=extra_bind_delta
    )
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="mlx_gnm_fbx_") as tmp:
        tmp_dir = Path(tmp)
        payload_npz = tmp_dir / "fbx_payload.npz"
        np.savez(
            payload_npz,
            v_bind=v_bind.astype(np.float32),
            j_bind=j_bind.astype(np.float32),
            quads=np.asarray(body.quads, dtype=np.int32),
            skinning_weights=np.asarray(body.skinning_weights, dtype=np.float32),
            rotations=rots.astype(np.float32),
            translation=trs.astype(np.float32),
            joint_parent_indices=np.asarray(body.joint_parent_indices, dtype=np.int32),
            joint_names=np.asarray(body.joint_names),
            fps=np.float32(asset.fps),
            include_mesh=np.bool_(include_mesh),
        )
        exe = find_blender_executable(blender_bin)
        cmd = [
            exe,
            "--background",
            "--python",
            str(BLENDER_FBX_SCRIPT_PATH),
            "--",
            "--payload",
            str(payload_npz),
            "--out",
            str(p),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not p.exists():
            raise RuntimeError(
                f"Blender FBX export failed (code {res.returncode}):\n"
                f"STDOUT:\n{res.stdout[-1200:]}\nSTDERR:\n{res.stderr[-1200:]}"
            )
    return p
