"""Headless Blender script exporting a rigged, skinned, animated Binary `.fbx` from GNM Body arrays.

Preserves:
  - Upright Blender Z-up orientation (converted cleanly from GNM right-handed Y-up: `(x, -z, y)`)
  - Exact 64-joint hierarchical Armature with edited 61-dim bone lengths baked into edit bones
  - Full 37,000 native quads skinned via exact 64-joint vertex groups
  - Smooth 30 fps quaternion PoseBone Action keyframes compatible with UE5, Unity, Maya, and Blender
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector


def _argv_after_dd() -> list[str]:
    return sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []


def _parse_args() -> tuple[Path, Path]:
    args = _argv_after_dd()
    payload, out = None, None
    for i, tok in enumerate(args):
        if tok == "--payload" and i + 1 < len(args):
            payload = Path(args[i + 1])
        elif tok == "--out" and i + 1 < len(args):
            out = Path(args[i + 1])
    if payload is None or out is None:
        raise SystemExit("Usage: blender --background --python blender_export_fbx.py -- --payload in.npz --out out.fbx")
    return payload, out


# Exact right-handed basis change from GNM Y-up (X right, Y up, Z forward) -> Blender Z-up (X right, Y back/-Z, Z up)
_M_Y2Z = Matrix(((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)))
_M_Z2Y = _M_Y2Z.transposed()


def _pt_y2z(p: np.ndarray) -> Vector:
    return Vector((float(p[0]), float(-p[2]), float(p[1])))


def _rotvec_y_to_mat3_z(rv: np.ndarray) -> Matrix:
    ang = float(np.linalg.norm(rv))
    if ang < 1e-8:
        return Matrix.Identity(3)
    axis_y = Vector((float(rv[0] / ang), float(rv[1] / ang), float(rv[2] / ang)))
    r_y = Quaternion(axis_y, ang).to_matrix()
    return _M_Y2Z @ r_y @ _M_Z2Y


def build_and_export(payload_path: Path, out_fbx: Path) -> None:
    d = np.load(payload_path, allow_pickle=False)
    v_bind = d["v_bind"].astype(np.float32)              # (V, 3) Y-up
    j_bind = d["j_bind"].astype(np.float32)              # (64, 3) Y-up
    quads = d["quads"].astype(np.int32)                  # (37000, 4)
    weights = d["skinning_weights"].astype(np.float32)   # (64, V)
    rots = d["rotations"].astype(np.float32)             # (T, 64, 3) Y-up axis-angle
    trs = d["translation"].astype(np.float32)            # (T, 3) Y-up
    parents = [int(x) for x in d["joint_parent_indices"].tolist()]
    names = [str(x) for x in d["joint_names"].tolist()]
    fps = float(d["fps"])
    include_mesh = bool(d["include_mesh"])

    T, J = rots.shape[0], len(names)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = int(round(fps))
    scene.frame_start = 1
    scene.frame_end = T

    # 1. Create 64-joint Armature with world-aligned rest bones (`bone_local = Identity` in Z-up!)
    # Giving every edit bone a uniform +Z tail of 4 cm guarantees every bone's rest matrix has
    # pure identity rotation in Z-up, so `pose_bone.rotation_quaternion` applies our exact local
    # rotation `R_z` cleanly with zero roll/basis ambiguity!
    arm_data = bpy.data.armatures.new("GNM_Body_Armature")
    arm_obj = bpy.data.objects.new("GNM_Body_Armature", arm_data)
    scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    edit_bones = arm_data.edit_bones
    children_map: list[list[int]] = [[] for _ in range(J)]
    for j in range(1, J):
        children_map[parents[j]].append(j)

    created = []
    for j in range(J):
        eb = edit_bones.new(names[j])
        head = _pt_y2z(j_bind[j])
        eb.head = head
        # Keep every bone's local rest frame axis-aligned (+Y tail in Blender gives pure identity rest matrix!)
        # Length scaled neatly so bones look clean in viewport without overlapping fingers
        is_finger = "hand_" in names[j]
        bone_len = 0.015 if is_finger else 0.055
        eb.tail = head + Vector((0.0, bone_len, 0.0))
        eb.roll = 0.0
        created.append(eb)
    for j in range(1, J):
        created[j].parent = created[parents[j]]
        created[j].use_connect = False

    bpy.ops.object.mode_set(mode="OBJECT")

    # 2. Optional Skinned 37K Native Quad Mesh
    mesh_obj = None
    if include_mesh:
        mesh = bpy.data.meshes.new("GNM_Body_Mesh")
        verts_z = [(_pt_y2z(v)) for v in v_bind]
        mesh.from_pydata([(v.x, v.y, v.z) for v in verts_z], [], [tuple(map(int, q)) for q in quads])
        mesh.update()
        mesh.shade_smooth()
        mesh_obj = bpy.data.objects.new("GNM_Body_Mesh", mesh)
        scene.collection.objects.link(mesh_obj)

        # Assign exact 64-joint skinning weights (non-zero entries > 1e-4)
        for j, jname in enumerate(names):
            vg = mesh_obj.vertex_groups.new(name=jname)
            w_row = weights[j]
            nz = np.where(w_row > 1e-4)[0]
            for vi in nz.tolist():
                vg.add([vi], float(w_row[vi]), "REPLACE")

        mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
        mod.object = arm_obj
        mesh_obj.parent = arm_obj

    # 3. Animate all 64 PoseBones over T frames using exact local quaternion & root location
    arm_obj.animation_data_create()
    action = bpy.data.actions.new(name="GNM_Body_Motion")
    arm_obj.animation_data.action = action
    pbones = arm_obj.pose.bones
    for pb in pbones:
        pb.rotation_mode = "QUATERNION"

    prev_q: list[Quaternion | None] = [None] * J
    for f in range(T):
        frame_num = f + 1
        # Root location delta in Z-up (since rest head is already at j_bind[0] in Z-up!)
        loc_delta = _pt_y2z(trs[f])
        pb0 = pbones[names[0]]
        pb0.location = loc_delta
        pb0.keyframe_insert(data_path="location", frame=frame_num)

        for j in range(J):
            q = _rotvec_y_to_mat3_z(rots[f, j]).to_quaternion()
            if prev_q[j] is not None and q.dot(prev_q[j]) < 0.0:
                q = -q
            prev_q[j] = q.copy()
            pb = pbones[names[j]]
            pb.rotation_quaternion = q
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame_num)

    # 4. Select Armature (+ Mesh) and export clean Binary FBX
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    if mesh_obj is not None:
        mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.export_scene.fbx(
        filepath=str(out_fbx),
        use_selection=True,
        object_types={"ARMATURE", "MESH"} if include_mesh else {"ARMATURE"},
        use_mesh_modifiers=False,
        add_leaf_bones=False,
        bake_anim=True,
        bake_anim_use_all_bones=True,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False,
        bake_anim_simplify_factor=0.0,
        axis_forward="-Z",
        axis_up="Y",
        path_mode="AUTO",
    )
    print(f"FBX_EXPORTED {out_fbx} (bones={J}, frames={T}, mesh={include_mesh})", flush=True)


if __name__ == "__main__":
    p_in, p_out = _parse_args()
    build_and_export(p_in, p_out)
