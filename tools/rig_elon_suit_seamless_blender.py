#!/usr/bin/env python3
"""Rig Seamless Zero-Patch Full-Head Wrapped `GNM` + 1-Island Hair + 54-Bone Suit in Blender 5.3.1."""

from __future__ import annotations

import json
import os
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Vector

REPO_ROOT = Path(__file__).resolve().parents[1]
SCR = Path(os.environ.get("MLX_GNM_SCRATCH", str(REPO_ROOT / "outputs" / "scratch" / "elon_suit")))
BUNDLE = SCR / "seamless_bundle"
OUT_GLB = Path(os.environ.get("MLX_GNM_OUT_GLB", str(REPO_ROOT / "outputs" / "studio_avatars" / "humanoit_drop" / "Elon_Musk_Suit_GNMHead.glb")))
QA_DIR = SCR / "seamless_qa"
QA_DIR.mkdir(parents=True, exist_ok=True)


def g2b(pt) -> Vector:
    return Vector((float(pt[0]), -float(pt[2]), float(pt[1])))


def g2b_delta(dv: np.ndarray) -> np.ndarray:
    out = np.empty_like(dv, dtype=np.float32)
    out[:, 0] = dv[:, 0]; out[:, 1] = -dv[:, 2]; out[:, 2] = dv[:, 1]
    return out


def seg_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a; ab2 = float(np.dot(ab, ab))
    if ab2 < 1e-10: return np.linalg.norm(pts - a[None, :], axis=1)
    t = np.clip(((pts - a[None, :]) @ ab) / ab2, 0.0, 1.0)
    return np.linalg.norm(pts - (a[None, :] + t[:, None] * ab[None, :]), axis=1)


def sstep(e0, e1, val: np.ndarray) -> np.ndarray:
    diff = e1 - e0
    t = np.clip((val - e0) / np.where(np.abs(diff) < 1e-6, 1e-6, diff), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def import_part(glb_name: str, obj_name: str):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(BUNDLE / glb_name))
    added = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    assert len(added) == 1
    ob = added[0]; ob.name = obj_name; ob.data.name = obj_name
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True); bpy.context.view_layer.objects.active = ob
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return ob


def build_armature(joints: dict) -> tuple[bpy.types.Object, list[str]]:
    specs = [
        ("mixamorigHips", None, "mixamorigHips", "mixamorigSpine"),
        ("mixamorigSpine", "mixamorigHips", "mixamorigSpine", "mixamorigSpine1"),
        ("mixamorigSpine1", "mixamorigSpine", "mixamorigSpine1", "mixamorigSpine2"),
        ("mixamorigSpine2", "mixamorigSpine1", "mixamorigSpine2", "mixamorigNeck"),
        ("mixamorigNeck", "mixamorigSpine2", "mixamorigNeck", "mixamorigHead"),
        ("mixamorigHead", "mixamorigNeck", "mixamorigHead", "mixamorigHeadTop_End"),
        ("left_eye", "mixamorigHead", "left_eye", "left_eye_end"),
        ("right_eye", "mixamorigHead", "right_eye", "right_eye_end"),
        ("mixamorigLeftShoulder", "mixamorigSpine2", "mixamorigLeftShoulder", "mixamorigLeftArm"),
        ("mixamorigLeftArm", "mixamorigLeftShoulder", "mixamorigLeftArm", "mixamorigLeftForeArm"),
        ("mixamorigLeftForeArm", "mixamorigLeftArm", "mixamorigLeftForeArm", "mixamorigLeftHand"),
        ("mixamorigLeftHand", "mixamorigLeftForeArm", "mixamorigLeftHand", "mixamorigLeftHandEnd"),
        ("mixamorigRightShoulder", "mixamorigSpine2", "mixamorigRightShoulder", "mixamorigRightArm"),
        ("mixamorigRightArm", "mixamorigRightShoulder", "mixamorigRightArm", "mixamorigRightForeArm"),
        ("mixamorigRightForeArm", "mixamorigRightArm", "mixamorigRightForeArm", "mixamorigRightHand"),
        ("mixamorigRightHand", "mixamorigRightForeArm", "mixamorigRightHand", "mixamorigRightHandEnd"),
        ("mixamorigLeftUpLeg", "mixamorigHips", "mixamorigLeftUpLeg", "mixamorigLeftLeg"),
        ("mixamorigLeftLeg", "mixamorigLeftUpLeg", "mixamorigLeftLeg", "mixamorigLeftFoot"),
        ("mixamorigLeftFoot", "mixamorigLeftLeg", "mixamorigLeftFoot", "mixamorigLeftToeBase"),
        ("mixamorigLeftToeBase", "mixamorigLeftFoot", "mixamorigLeftToeBase", "mixamorigLeftToe_End"),
        ("mixamorigRightUpLeg", "mixamorigHips", "mixamorigRightUpLeg", "mixamorigRightLeg"),
        ("mixamorigRightLeg", "mixamorigRightUpLeg", "mixamorigRightLeg", "mixamorigRightFoot"),
        ("mixamorigRightFoot", "mixamorigRightLeg", "mixamorigRightFoot", "mixamorigRightToeBase"),
        ("mixamorigRightToeBase", "mixamorigRightFoot", "mixamorigRightToeBase", "mixamorigRightToe_End"),
    ]
    # 11 functional secondary & anti-twist bones (54 -> 65 bones, 100% left-right symmetric!)
    sec_specs = [
        ("mixamorigLeftArmTwist", "mixamorigLeftArm", "mixamorigLeftArmTwist", "mixamorigLeftForeArm"),
        ("mixamorigRightArmTwist", "mixamorigRightArm", "mixamorigRightArmTwist", "mixamorigRightForeArm"),
        ("mixamorigLeftForeArmTwist", "mixamorigLeftForeArm", "mixamorigLeftForeArmTwist", "mixamorigLeftHand"),
        ("mixamorigRightForeArmTwist", "mixamorigRightForeArm", "mixamorigRightForeArmTwist", "mixamorigRightHand"),
        ("Sec_Tie_01", "mixamorigSpine2", "Sec_Tie_01", "Sec_Tie_02"),
        ("Sec_Tie_02", "Sec_Tie_01", "Sec_Tie_02", "Sec_Tie_03"),
        ("Sec_Tie_03", "Sec_Tie_02", "Sec_Tie_03", "Sec_Tie_End"),
        ("Sec_CoatFront_L", "mixamorigHips", "Sec_CoatFront_L", "Sec_CoatFront_L_End"),
        ("Sec_CoatFront_R", "mixamorigHips", "Sec_CoatFront_R", "Sec_CoatFront_R_End"),
        ("Sec_CoatBack_L", "mixamorigHips", "Sec_CoatBack_L", "Sec_CoatBack_L_End"),
        ("Sec_CoatBack_R", "mixamorigHips", "Sec_CoatBack_R", "Sec_CoatBack_R_End"),
    ]
    for s_row in sec_specs:
        if s_row[2] in joints and s_row[3] in joints:
            specs.append(s_row)
    for cap_s in ("Left", "Right"):
        hbn = f"mixamorig{cap_s}Hand"
        for dig in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            b1, b2, b3, b4 = [f"mixamorig{cap_s}Hand{dig}{k}" for k in (1, 2, 3, 4)]
            if b1 in joints and b4 in joints:
                specs.extend([(b1, hbn, b1, b2), (b2, b1, b2, b3), (b3, b2, b3, b4)])
    arm_data = bpy.data.armatures.new("Skeleton")
    arm_obj = bpy.data.objects.new("Skeleton", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    ebones = {}
    for name, parent, hk, tk in specs:
        eb = arm_data.edit_bones.new(name)
        eb.head = g2b(joints[hk]); eb.tail = g2b(joints[tk])
        if parent is not None:
            eb.parent = ebones[parent]
            no_conn = ("eye" in name) or ("Twist" in name) or name.startswith("Sec_")
            eb.use_connect = (eb.head - ebones[parent].tail).length < 0.002 and (not no_conn)
        ebones[name] = eb
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj, [s[0] for s in specs]


def skin_suit_body(mesh_obj, arm_obj, joints: dict, bone_names: list[str]) -> None:
    specs_body = [
        n for n in bone_names
        if "eye" not in n
        and "Twist" not in n
        and not n.startswith("Sec_")
        and not any(d in n for d in ("Thumb", "Index", "Middle", "Ring", "Pinky"))
        and n != "mixamorigHead"
    ]
    me = mesh_obj.data; n_v = len(me.vertices)
    pts = np.empty(n_v * 3, np.float32); me.vertices.foreach_get("co", pts); pts = pts.reshape(-1, 3)
    q_pts = np.round(pts * 2e4).astype(np.int64)
    _, uniq_idx, inv_idx = np.unique(q_pts, axis=0, return_index=True, return_inverse=True)
    u_pts = pts[uniq_idx]; n_u, n_b = len(u_pts), len(bone_names)
    weights_u = np.zeros((n_u, n_b), np.float64)
    xs, ys, zs = u_pts[:, 0], u_pts[:, 1], u_pts[:, 2]
    arm_sep = 0.215 + 0.26 * np.maximum(0.0, 1.39 - zs)
    in_arm_l = sstep(arm_sep - 0.035, arm_sep + 0.035, xs) * sstep(0.76, 0.84, zs) * sstep(1.56, 1.48, zs)
    in_arm_r = sstep(arm_sep - 0.035, arm_sep + 0.035, -xs) * sstep(0.76, 0.84, zs) * sstep(1.56, 1.48, zs)
    in_torso = np.clip(1.0 - in_arm_l - in_arm_r, 0.0, 1.0)
    tail_map = {
        "mixamorigHips": "mixamorigSpine", "mixamorigSpine": "mixamorigSpine1",
        "mixamorigSpine1": "mixamorigSpine2", "mixamorigSpine2": "mixamorigNeck",
        "mixamorigNeck": "mixamorigHead",
        "mixamorigLeftShoulder": "mixamorigLeftArm", "mixamorigLeftArm": "mixamorigLeftForeArm",
        "mixamorigLeftForeArm": "mixamorigLeftHand", "mixamorigLeftHand": "mixamorigLeftHandEnd",
        "mixamorigRightShoulder": "mixamorigRightArm", "mixamorigRightArm": "mixamorigRightForeArm",
        "mixamorigRightForeArm": "mixamorigRightHand", "mixamorigRightHand": "mixamorigRightHandEnd",
        "mixamorigLeftUpLeg": "mixamorigLeftLeg", "mixamorigLeftLeg": "mixamorigLeftFoot",
        "mixamorigLeftFoot": "mixamorigLeftToeBase", "mixamorigLeftToeBase": "mixamorigLeftToe_End",
        "mixamorigRightUpLeg": "mixamorigRightLeg", "mixamorigRightLeg": "mixamorigRightFoot",
        "mixamorigRightFoot": "mixamorigRightToeBase", "mixamorigRightToeBase": "mixamorigRightToe_End",
    }
    for bi, name in enumerate(bone_names):
        if name not in specs_body: continue
        a, b = np.array(g2b(joints[name]), np.float64), np.array(g2b(joints[tail_map[name]]), np.float64)
        d = seg_dist(u_pts, a, b)
        sig = 0.068 if "Neck" in name else (0.075 if "Hand" in name else (0.095 if ("Arm" in name or "Shoulder" in name) else (0.085 if ("Foot" in name or "Toe" in name) else (0.115 if "Leg" in name else (0.130 if "Hips" in name else 0.140)))))
        w = np.exp(-0.5 * (d / sig) ** 2.2)
        if any(k in name for k in ("LeftArm", "LeftForeArm", "LeftHand")): w *= in_arm_l
        elif any(k in name for k in ("RightArm", "RightForeArm", "RightHand")): w *= in_arm_r
        elif "LeftShoulder" in name: w *= sstep(0.01, 0.10, xs) * sstep(1.32, 1.42, zs) * in_torso
        elif "RightShoulder" in name: w *= sstep(0.01, 0.10, -xs) * sstep(1.32, 1.42, zs) * in_torso
        elif any(k in name for k in ("LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToe")): w *= sstep(-0.025, 0.030, xs) * sstep(0.98, 0.87, zs)
        elif any(k in name for k in ("RightUpLeg", "RightLeg", "RightFoot", "RightToe")): w *= sstep(-0.025, 0.030, -xs) * sstep(0.98, 0.87, zs)
        elif name == "mixamorigNeck": w *= sstep(1.55, 1.615, zs) * 0.65 * in_torso
        elif name in ("mixamorigHips", "mixamorigSpine", "mixamorigSpine1", "mixamorigSpine2"):
            w *= in_torso
            if name == "mixamorigHips": w *= sstep(1.18, 1.02, zs) * sstep(0.76, 0.86, zs)
            elif name == "mixamorigSpine": w *= sstep(0.92, 1.04, zs) * sstep(1.30, 1.18, zs)
            elif name == "mixamorigSpine1": w *= sstep(1.08, 1.20, zs) * sstep(1.44, 1.32, zs)
            elif name == "mixamorigSpine2": w *= sstep(1.24, 1.36, zs)
        weights_u[:, bi] = w

    zero_u = np.where(weights_u.sum(axis=1) < 1e-8)[0]
    if len(zero_u) > 0:
        ds = np.stack([seg_dist(u_pts[zero_u], np.array(g2b(joints[n])), np.array(g2b(joints[tail_map[n]]))) for n in specs_body], axis=1)
        for li, ui in enumerate(zero_u):
            weights_u[ui, bone_names.index(specs_body[int(np.argmin(ds[li]))])] = 1.0

    # Normalize core weights first, then smoothly split exact local fractions onto the 11 twist & cloth-physics bones!
    weights_u /= np.maximum(weights_u.sum(axis=1, keepdims=True), 1e-12)
    bidx = {n: i for i, n in enumerate(bone_names)}

    # 1) Upper-arm & Forearm Anti-Candy-Wrapper Twist split (exact sum invariant at rest pose!)
    for p_bn, c_bn, tw_bn in (
        ("mixamorigLeftArm", "mixamorigLeftForeArm", "mixamorigLeftArmTwist"),
        ("mixamorigRightArm", "mixamorigRightForeArm", "mixamorigRightArmTwist"),
        ("mixamorigLeftForeArm", "mixamorigLeftHand", "mixamorigLeftForeArmTwist"),
        ("mixamorigRightForeArm", "mixamorigRightHand", "mixamorigRightForeArmTwist"),
    ):
        if tw_bn in bidx and p_bn in bidx:
            pa = np.array(g2b(joints[p_bn]), np.float64)
            pb = np.array(g2b(joints[c_bn]), np.float64)
            ab = pb - pa
            t_seg = np.clip(((u_pts - pa[None, :]) @ ab) / max(float(np.dot(ab, ab)), 1e-8), 0.0, 1.0)
            frac = sstep(0.28, 0.88, t_seg)
            w_take = weights_u[:, bidx[p_bn]] * frac
            weights_u[:, bidx[p_bn]] -= w_take
            weights_u[:, bidx[tw_bn]] += w_take

    # 2) Necktie 3-segment inertial physics blend (front chest in Blender: ys < -0.095, |xs| < 0.048, zs in [1.16, 1.52])
    if all(k in bidx for k in ("Sec_Tie_01", "Sec_Tie_02", "Sec_Tie_03")):
        tie_env = sstep(0.050, 0.022, np.abs(xs - 0.004)) * sstep(-0.088, -0.118, ys) * sstep(1.155, 1.195, zs) * sstep(1.525, 1.490, zs) * in_torso
        w_t1 = tie_env * sstep(1.365, 1.430, zs) * 0.45
        w_t2 = tie_env * sstep(1.260, 1.320, zs) * sstep(1.445, 1.385, zs) * 0.62
        w_t3 = tie_env * sstep(1.335, 1.275, zs) * 0.72
        w_tie_tot = np.clip(w_t1 + w_t2 + w_t3, 0.0, 0.72)
        if w_tie_tot.max() > 1e-4:
            scale_t = w_tie_tot / np.maximum(w_t1 + w_t2 + w_t3, 1e-8)
            weights_u *= (1.0 - w_tie_tot)[:, None]
            weights_u[:, bidx["Sec_Tie_01"]] += w_t1 * scale_t
            weights_u[:, bidx["Sec_Tie_02"]] += w_t2 * scale_t
            weights_u[:, bidx["Sec_Tie_03"]] += w_t3 * scale_t

    # 3) Suit jacket front/back hem physics blend (zs in [0.87, 1.06], outside inner thigh cleft)
    hem_z = sstep(1.065, 0.995, zs) * sstep(0.865, 0.905, zs) * in_torso
    for h_bn, sgn_x, is_front in (
        ("Sec_CoatFront_L", +1.0, True),
        ("Sec_CoatFront_R", -1.0, True),
        ("Sec_CoatBack_L", +1.0, False),
        ("Sec_CoatBack_R", -1.0, False),
    ):
        if h_bn not in bidx:
            continue
        side_m = sstep(0.035, 0.075, xs * sgn_x) * sstep(0.225, 0.175, xs * sgn_x)
        fb_m = sstep(-0.065, -0.108, ys) if is_front else sstep(0.065, 0.108, ys)
        w_hem = np.clip(hem_z * side_m * fb_m * 0.58, 0.0, 0.58)
        if w_hem.max() > 1e-4:
            weights_u *= (1.0 - w_hem)[:, None]
            weights_u[:, bidx[h_bn]] += w_hem

    weights = weights_u[inv_idx]
    mesh_obj.vertex_groups.clear()
    vgs = [mesh_obj.vertex_groups.new(name=n) for n in bone_names]
    top_idx = np.argsort(-weights, axis=1)[:, :4]
    top_w = np.take_along_axis(weights, top_idx, axis=1)
    top_w /= np.maximum(top_w.sum(axis=1, keepdims=True), 1e-12)
    for bi in range(n_b):
        vg = vgs[bi]
        for k in range(4):
            for vi in np.where((top_idx[:, k] == bi) & (top_w[:, k] > 1e-4))[0].tolist():
                vg.add([vi], float(top_w[vi, k]), "REPLACE")
    mesh_obj.parent = arm_obj
    mod = mesh_obj.modifiers.new("Armature", "ARMATURE"); mod.object = arm_obj
    print(f"Skinned SuitBody ({n_v} verts, fallback zero={len(zero_u)})")


def skin_part(mesh_obj, arm_obj, mode: str) -> None:
    me = mesh_obj.data; n_v = len(me.vertices)
    pts = np.empty(n_v * 3, np.float32); me.vertices.foreach_get("co", pts); pts = pts.reshape(-1, 3)
    mesh_obj.vertex_groups.clear()
    if mode == "head_neck":
        vg_h = mesh_obj.vertex_groups.new(name="mixamorigHead")
        vg_n = mesh_obj.vertex_groups.new(name="mixamorigNeck")
        vg_s = mesh_obj.vertex_groups.new(name="mixamorigSpine2")
        hw_p = BUNDLE / "head_weights.npz"
        if hw_p.exists():
            hwd = np.load(hw_p)
            w_h, w_n, w_s = hwd["w_head"].astype(np.float32), hwd["w_neck"].astype(np.float32), hwd["w_spine2"].astype(np.float32)
            assert len(w_h) == n_v, f"head_weights mismatch {len(w_h)} vs {n_v}"
        else:
            zs = pts[:, 2]
            w_h = sstep(1.608, 1.658, zs)
            w_s = sstep(1.610, 1.560, zs) * 1.0
            w_n = np.clip(1.0 - w_h - w_s, 0.0, 1.0)
        tot = np.maximum(w_h + w_n + w_s, 1e-6)
        w_h, w_n, w_s = w_h / tot, w_n / tot, w_s / tot
        for i in range(n_v):
            if w_h[i] > 1e-4: vg_h.add([i], float(w_h[i]), "REPLACE")
            if w_n[i] > 1e-4: vg_n.add([i], float(w_n[i]), "REPLACE")
            if w_s[i] > 1e-4: vg_s.add([i], float(w_s[i]), "REPLACE")
    elif mode == "eyes":
        vg_l = mesh_obj.vertex_groups.new(name="left_eye")
        vg_r = mesh_obj.vertex_groups.new(name="right_eye")
        l_i = np.where(pts[:, 0] >= 0.0)[0].tolist(); r_i = np.where(pts[:, 0] < 0.0)[0].tolist()
        if l_i: vg_l.add(l_i, 1.0, "REPLACE")
        if r_i: vg_r.add(r_i, 1.0, "REPLACE")
    elif mode == "hands":
        hw = np.load(BUNDLE / "hand_weights.npz")
        bnames = [str(n) for n in hw["bone_names"]]
        w = hw["weights"].astype(np.float32)
        vgs = [mesh_obj.vertex_groups.new(name=n) for n in bnames]
        ti = np.argsort(-w, axis=1)[:, :4]
        tw = np.take_along_axis(w, ti, axis=1)
        tw /= np.maximum(tw.sum(axis=1, keepdims=True), 1e-8)
        for bi in range(len(bnames)):
            vg = vgs[bi]
            for k in range(4):
                for vi in np.where((ti[:, k] == bi) & (tw[:, k] > 1e-4))[0].tolist():
                    vg.add([vi], float(tw[vi, k]), "REPLACE")
    else:
        vg = mesh_obj.vertex_groups.new(name="mixamorigHead")
        vg.add(list(range(n_v)), 1.0, "REPLACE")
    mesh_obj.parent = arm_obj
    mod = mesh_obj.modifiers.new("Armature", "ARMATURE"); mod.object = arm_obj
    print(f"Skinned {mesh_obj.name:15s} ({n_v:5d} verts, mode={mode})")


def apply_morphs(mesh_obj, morph_names: list[str], dv_gltf: np.ndarray) -> None:
    me = mesh_obj.data; n_v = len(me.vertices)
    assert dv_gltf.shape[1] == n_v, f"{mesh_obj.name} v={n_v} vs {dv_gltf.shape[1]}"
    pts = np.empty(n_v * 3, np.float32); me.vertices.foreach_get("co", pts); pts = pts.reshape(-1, 3)
    if me.shape_keys is None:
        mesh_obj.shape_key_add(name="Basis", from_mix=False)
    for mi, nm in enumerate(morph_names):
        sk = mesh_obj.shape_key_add(name=nm, from_mix=False)
        sk.data.foreach_set("co", (pts + g2b_delta(dv_gltf[mi].astype(np.float32))).reshape(-1))
        sk.value = 0.0
    print(f"Applied {len(morph_names)} native GNM morphs -> {mesh_obj.name}")


def make_expr_sheet(paths: list[Path], out_path: Path) -> None:
    imgs = []
    for p in paths:
        im = bpy.data.images.load(str(p), check_existing=False)
        w, h = im.size[0], im.size[1]
        arr = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(arr)
        imgs.append(arr.reshape(h, w, 4)[::-1, :, :3])
        bpy.data.images.remove(im)
    h, w, _ = imgs[0].shape
    grid = np.zeros((h * 2, w * 3, 4), np.float32); grid[..., 3] = 1.0
    for idx, arr in enumerate(imgs[:6]):
        r, c = idx // 3, idx % 3
        grid[r * h : (r + 1) * h, c * w : (c + 1) * w, :3] = arr
    out_im = bpy.data.images.new("expr_sheet", width=w * 3, height=h * 2, alpha=False)
    out_im.pixels.foreach_set(grid[::-1].reshape(-1))
    out_im.file_format = "JPEG"; out_im.filepath_raw = str(out_path); out_im.save()
    bpy.data.images.remove(out_im)


def attach_normal_map(obj, nrm_path: Path, strength: float = 0.55) -> None:
    if not nrm_path.exists() or not obj.data.materials:
        return
    mat = obj.data.materials[0]
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        return
    tex = nt.nodes.new("ShaderNodeTexImage")
    im = bpy.data.images.load(str(nrm_path), check_existing=False)
    im.colorspace_settings.name = "Non-Color"
    im.pack()
    tex.image = im
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = float(strength)
    nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    print(f"Attached Normal Map {nrm_path.name} (strength={strength:.2f}) -> {obj.name}")


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    meta = json.loads((BUNDLE / "seamless_meta.json").read_text())
    joints = meta["joints"]
    morph_data = np.load(BUNDLE / "seamless_morphs.npz")
    morph_names = [str(n) for n in morph_data["morph_names"]]

    suit_obj = import_part("SuitBody.glb", "SuitBody")
    head_obj = import_part("GNMFullHead.glb", "GNMFullHead")
    eyes_obj = import_part("GNMHeadEyes.glb", "GNMHeadEyes")
    cornea_obj = import_part("GNMHeadCornea.glb", "GNMHeadCornea")
    mouth_obj = import_part("GNMHeadMouth.glb", "GNMHeadMouth")
    hair_obj = import_part("ElonHair.glb", "ElonHair")
    cards_obj = import_part("ElonHairCards.glb", "ElonHairCards") if (BUNDLE / "ElonHairCards.glb").exists() else None
    lashes_obj = import_part("ElonEyelashes.glb", "ElonEyelashes") if (BUNDLE / "ElonEyelashes.glb").exists() else None
    tear_obj = import_part("ElonTearLine.glb", "ElonTearLine") if (BUNDLE / "ElonTearLine.glb").exists() else None
    hands_obj = import_part("GNMHands.glb", "GNMHands")

    smooth_objs = [head_obj, eyes_obj, cornea_obj, mouth_obj, hair_obj, hands_obj] + [o for o in (cards_obj, lashes_obj, tear_obj) if o]
    for ob in smooth_objs:
        ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
        ob.data.update()

    attach_normal_map(head_obj, BUNDLE / "GNMFullHead_normal.png", strength=0.42)
    attach_normal_map(suit_obj, BUNDLE / "SuitBody_normal.png", strength=0.58)
    attach_normal_map(hair_obj, BUNDLE / "ElonHair_normal.png", strength=0.75)
    if cards_obj:
        attach_normal_map(cards_obj, BUNDLE / "ElonHairCards_normal.png", strength=0.82)

    morph_objs = {
        "GNMFullHead": head_obj,
        "GNMHeadEyes": eyes_obj,
        "GNMHeadCornea": cornea_obj,
        "GNMHeadMouth": mouth_obj,
    }
    if lashes_obj and "ElonEyelashes_dv" in morph_data:
        morph_objs["ElonEyelashes"] = lashes_obj
    if tear_obj and "ElonTearLine_dv" in morph_data:
        morph_objs["ElonTearLine"] = tear_obj
    for nm, ob in morph_objs.items():
        apply_morphs(ob, morph_names, morph_data[f"{nm}_dv"])

    arm_obj, bone_names = build_armature(joints)
    skin_suit_body(suit_obj, arm_obj, joints, bone_names)
    skin_part(head_obj, arm_obj, "head_neck")
    skin_part(eyes_obj, arm_obj, "eyes")
    skin_part(cornea_obj, arm_obj, "head")
    skin_part(mouth_obj, arm_obj, "head")
    skin_part(hair_obj, arm_obj, "head")
    if cards_obj:
        skin_part(cards_obj, arm_obj, "head")
    if lashes_obj:
        skin_part(lashes_obj, arm_obj, "head")
    if tear_obj:
        skin_part(tear_obj, arm_obj, "head")
    skin_part(hands_obj, arm_obj, "hands")

    # Cinematic skin lookdev in Blender EEVEE QA (warm subtle SSS + glossy wet cornea & tear-line!)
    if head_obj.data.materials:
        hmat = head_obj.data.materials[0]; hmat.use_nodes = True
        hbsdf = hmat.node_tree.nodes.get("Principled BSDF")
        if hbsdf:
            if "Subsurface Weight" in hbsdf.inputs: hbsdf.inputs["Subsurface Weight"].default_value = 0.08
            if "Subsurface Scale" in hbsdf.inputs: hbsdf.inputs["Subsurface Scale"].default_value = 0.008
            if "Coat Weight" in hbsdf.inputs: hbsdf.inputs["Coat Weight"].default_value = 0.14
            if "Coat Roughness" in hbsdf.inputs: hbsdf.inputs["Coat Roughness"].default_value = 0.36
    if tear_obj and tear_obj.data.materials:
        tmat = tear_obj.data.materials[0]; tmat.use_nodes = True
        tbsdf = tmat.node_tree.nodes.get("Principled BSDF")
        if tbsdf:
            tbsdf.inputs["Base Color"].default_value = (0.96, 0.90, 0.90, 1.0)
            tbsdf.inputs["Alpha"].default_value = 0.24
            tbsdf.inputs["Roughness"].default_value = 0.03
            if "Specular IOR Level" in tbsdf.inputs: tbsdf.inputs["Specular IOR Level"].default_value = 0.95

    if cornea_obj.data.materials:
        mat = cornea_obj.data.materials[0]; mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
            bsdf.inputs["Alpha"].default_value = 0.04
            bsdf.inputs["Roughness"].default_value = 0.03
            if "Specular IOR Level" in bsdf.inputs: bsdf.inputs["Specular IOR Level"].default_value = 0.95

    OUT_GLB.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(OUT_GLB), export_format="GLB",
        export_texcoords=True, export_normals=True, export_tangents=True,
        export_materials="EXPORT",
        export_yup=True, export_skins=True, export_morph=True,
        export_morph_normal=True, export_all_influences=False,
    )
    print(f"EXPORTED {OUT_GLB} ({OUT_GLB.stat().st_size/1e6:.2f} MB) | bones={len(bone_names)} morphs={len(morph_names)}")

    sc = bpy.context.scene; sc.render.engine = "BLENDER_EEVEE"
    sc.world = bpy.data.worlds.new("W"); sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.58, 0.60, 0.64, 1.0); bg.inputs[1].default_value = 0.48
    for nm, loc, en, sz in [
        ("Key", (1.2, -2.5, 2.3), 108, 1.8), ("Fill", (-1.5, -2.0, 1.7), 44, 2.2),
        ("Rim", (0.2, 2.2, 2.1), 72, 1.8), ("EyeCatch", (0.35, -1.1, 2.00), 16, 0.35),
    ]:
        ld = bpy.data.lights.new(nm, type="AREA"); ld.energy = en; ld.size = sz
        lo = bpy.data.objects.new(nm, ld); sc.collection.objects.link(lo); lo.location = loc
        lo.rotation_euler = (Vector((0, 0, 1.45)) - lo.location).to_track_quat("-Z", "Y").to_euler()

    cd = bpy.data.cameras.new("C"); cam = bpy.data.objects.new("C", cd)
    sc.collection.objects.link(cam); sc.camera = cam
    sc.view_settings.view_transform = "AgX"

    def shoot(fn: str, pos, tgt, lens=55, rx=640, ry=800):
        sc.render.resolution_x = rx; sc.render.resolution_y = ry; cd.lens = lens
        cam.location = pos
        cam.rotation_euler = (Vector(tgt) - cam.location).to_track_quat("-Z", "Y").to_euler()
        out_p = QA_DIR / fn; sc.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        return out_p

    shoot("s_front.png", (0.0, -3.25, 1.06), (0.0, 0.0, 0.96), 55)
    shoot("s_side.png", (3.25, 0.0, 1.06), (0.0, 0.0, 0.96), 55)
    shoot("s_back.png", (0.0, 3.25, 1.06), (0.0, 0.0, 0.96), 55)
    shoot("s_head_closeup.png", (0.0, -0.78, 1.73), (0.0, 0.0, 1.725), 85)
    shoot("s_head_34.png", (0.48, -0.64, 1.75), (0.0, 0.0, 1.725), 85)
    shoot("s_head_side.png", (0.78, 0.0, 1.74), (0.0, 0.0, 1.73), 85)
    shoot("s_head_back.png", (0.0, 0.78, 1.74), (0.0, 0.0, 1.73), 85)

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")
    pb = arm_obj.pose.bones
    for dig in ("Middle", "Ring", "Pinky"):
        for ph in (1, 2, 3):
            bn = f"mixamorigLeftHand{dig}{ph}"
            if bn in pb: pb[bn].rotation_mode = "XYZ"; pb[bn].rotation_euler = Euler((0.0, 0.0, -0.85), "XYZ")
    bpy.context.view_layer.update()
    shoot("s_hand_pose.png", (0.58, -0.52, 0.98), (0.54, -0.05, 0.96), 85, 560, 560)
    for dig in ("Middle", "Ring", "Pinky"):
        for ph in (1, 2, 3):
            bn = f"mixamorigLeftHand{dig}{ph}"
            if bn in pb: pb[bn].rotation_euler = Euler((0, 0, 0), "XYZ")
    # Frame-355 stress test: 29 deg downward nod + 19 deg yaw -> verify ZERO chin collapse or mouth tear!
    pb["mixamorigNeck"].rotation_mode = "XYZ"; pb["mixamorigNeck"].rotation_euler = Euler((np.deg2rad(11.0), np.deg2rad(7.0), 0.0), "XYZ")
    pb["mixamorigHead"].rotation_mode = "XYZ"; pb["mixamorigHead"].rotation_euler = Euler((np.deg2rad(18.0), np.deg2rad(12.0), 0.0), "XYZ")
    bpy.context.view_layer.update()
    shoot("s_nod355_qa.png", (0.0, -0.78, 1.72), (0.0, 0.0, 1.70), 85)
    pb["mixamorigNeck"].rotation_euler = Euler((0, 0, 0), "XYZ")
    pb["mixamorigHead"].rotation_euler = Euler((0, 0, 0), "XYZ")
    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode="OBJECT")

    def set_expr(vals: dict[str, float]) -> None:
        for ob in morph_objs.values():
            if ob.data.shape_keys:
                for kb in ob.data.shape_keys.key_blocks:
                    if kb.name != "Basis": kb.value = float(vals.get(kb.name, 0.0))
        bpy.context.view_layer.update()

    expr_cfgs = [
        ("exprS_0_neutral.png", {}),
        ("exprS_1_blink.png", {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0}),
        ("exprS_2_smile.png", {"mouthSmileLeft": 0.90, "mouthSmileRight": 0.90, "cheekSquintLeft": 0.25, "cheekSquintRight": 0.25}),
        ("exprS_3_jawopen.png", {"jawOpen": 0.90}),
        ("exprS_4_tongue.png", {"jawOpen": 0.72, "tongueOut": 1.0}),
        ("exprS_5_browwide.png", {"browInnerUp": 0.90, "browOuterUpLeft": 0.80, "browOuterUpRight": 0.80, "eyeWideLeft": 0.85, "eyeWideRight": 0.85}),
    ]
    expr_paths = [shoot(fn, (0.0, -0.68, 1.725), (0.0, 0.0, 1.720), 88, 480, 560) for fn, cfg in expr_cfgs if set_expr(cfg) is None]
    make_expr_sheet(expr_paths, SCR / "exprS_sheet.jpg")
    print("DONE_SEAMLESS_RIG_QA")


if __name__ == "__main__":
    main()
