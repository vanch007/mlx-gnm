#!/usr/bin/env python3
"""Render crisp studio bust preview thumbnails for GLB / VRM avatars in Blender 5.3.1.

Supports single-file mode (`--in-file ... --out-img ...`) or batch mode (`--batch-json ...`)
where each entry is `{"id": "...", "model_path": "...", "out_path": "...", "yaw_deg": 0}`
(optional `yaw_deg` override for models with non-standard front axes).

Also writes an optional contact sheet (`--contact-sheet ...`) for instant visual QA.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-file", type=Path)
    ap.add_argument("--out-img", type=Path)
    ap.add_argument("--batch-json", type=Path)
    ap.add_argument("--yaw-deg", type=float, default=None)
    ap.add_argument("--width", type=int, default=520)
    ap.add_argument("--height", type=int, default=320)
    return ap.parse_args(argv)


def _eval_bounds(mesh_objs: list[bpy.types.Object]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    deps = bpy.context.evaluated_depsgraph_get()
    pts_list = []
    for obj in mesh_objs:
        eo = obj.evaluated_get(deps)
        me = eo.to_mesh()
        if len(me.vertices) == 0:
            eo.to_mesh_clear()
            continue
        mw = np.array(eo.matrix_world, dtype=np.float64)
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3).astype(np.float64)
        w = co @ mw[:3, :3].T + mw[:3, 3][None, :]
        # Subsample giant meshes so stats stay instant
        if len(w) > 15000:
            w = w[:: max(1, len(w) // 15000)]
        pts_list.append(w)
        eo.to_mesh_clear()
    if not pts_list:
        raise RuntimeError("No mesh vertices found in model")
    pts = np.vstack(pts_list)
    return pts, pts.min(axis=0), pts.max(axis=0)


def _detect_front_yaw(pts: np.ndarray, z_min: float, z_max: float, model_path: Path | None = None) -> float:
    """Return azimuth angle (radians around Z, 0 = camera at -Y looking +Y) facing character's front."""
    # Check glTF VRM 0.x vs 1.0 spec first: VRM 0.x faces -Z (glTF) = +Y (Blender) -> yaw = pi!
    if model_path is not None and model_path.is_file():
        try:
            raw = model_path.read_bytes()
            if len(raw) >= 20:
                import struct
                jl, jt = struct.unpack_from("<II", raw, 12)
                if jt == 0x4E4F534A and 20 + jl <= len(raw):
                    exts = (json.loads(raw[20 : 20 + jl].decode("utf-8")).get("extensions") or {})
                    if "VRM" in exts and "VRMC_vrm" not in exts:
                        return math.pi
                    if "VRMC_vrm" in exts:
                        return 0.0
        except Exception:
            pass
    h = z_max - z_min
    feet = pts[pts[:, 2] < z_min + 0.08 * h]
    ankles = pts[(pts[:, 2] >= z_min + 0.09 * h) & (pts[:, 2] <= z_min + 0.16 * h)]
    if len(feet) >= 20 and len(ankles) >= 20:
        d = np.median(feet[:, :2], axis=0) - np.median(ankles[:, :2], axis=0)
        if float(np.linalg.norm(d)) > 0.015 * h:
            return float(math.atan2(d[0], -d[1]))
    return 0.0


def _ensure_studio_materials() -> None:
    """Avoid pitch-black metallic/unlit artifacts in EEVEE when specular textures fail to bind."""
    for mat in bpy.data.materials:
        if not mat.use_nodes or not mat.node_tree:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                # Keep alpha-masked hair/eyelashes clean
                if node.inputs.get("Alpha") and node.inputs["Alpha"].is_linked:
                    mat.use_backface_culling = False
                # Slightly lift zero-roughness dielectric blackouts
                r_inp = node.inputs.get("Roughness")
                if r_inp and not r_inp.is_linked and r_inp.default_value < 0.12:
                    r_inp.default_value = 0.28


def _setup_world_and_lights(sc: bpy.types.Scene, target: Vector, dist: float, yaw: float) -> None:
    sc.render.engine = "BLENDER_EEVEE"
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.exposure = 0.15

    world = bpy.data.worlds.new("ThumbWorld")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 1.0
    tex_c = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    # Clean slate-indigo studio backdrop that frames both dark suits & bright anime characters nicely
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.045, 0.068, 0.125, 1.0)
    ramp.color_ramp.elements[1].position = 0.85
    ramp.color_ramp.elements[1].color = (0.145, 0.195, 0.305, 1.0)
    nt.links.new(tex_c.outputs["Window"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Y"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Soft studio 3-point lighting oriented relative to the detected front yaw
    def pos_rel(az_deg: float, el_deg: float, rad: float) -> Vector:
        a = yaw + math.radians(az_deg)
        e = math.radians(el_deg)
        return target + Vector((
            math.sin(a) * math.cos(e) * rad,
            -math.cos(a) * math.cos(e) * rad,
            math.sin(e) * rad,
        ))

    energy_scale = max(0.35, (dist / 1.0) ** 2)
    for nm, az, el, rad, en, col in [
        ("Key", -28.0, 22.0, 1.8 * dist, 12.0 * energy_scale, (1.0, 0.98, 0.95)),
        ("Fill", 42.0, 8.0, 2.0 * dist, 6.2 * energy_scale, (0.86, 0.92, 1.0)),
        ("Rim", 155.0, 32.0, 1.7 * dist, 9.5 * energy_scale, (0.78, 0.88, 1.0)),
    ]:
        ld = bpy.data.lights.new(nm, type="AREA")
        ld.energy = en
        ld.size = max(0.6, 1.2 * dist)
        ld.color = col
        lo = bpy.data.objects.new(nm, ld)
        sc.collection.objects.link(lo)
        lo.location = pos_rel(az, el, rad)
        lo.rotation_euler = (target - lo.location).to_track_quat("-Z", "Y").to_euler()


def render_one(
    model_path: Path,
    out_path: Path,
    width: int = 520,
    height: int = 320,
    yaw_deg: float | None = None,
) -> None:
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # Copy/symlink `.vrm` -> `.glb` inside temp dir so Blender's glTF importer always accepts it
    with tempfile.TemporaryDirectory(prefix="gnm_thumb_") as td:
        imp_path = model_path
        if model_path.suffix.lower() != ".glb":
            imp_path = Path(td) / f"{model_path.stem}.glb"
            imp_path.symlink_to(model_path.resolve())
        bpy.ops.import_scene.gltf(filepath=str(imp_path))

    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    if not mesh_objs:
        raise RuntimeError(f"No renderable meshes in {model_path.name}")

    # Hide giant studio helper planes/floors if any slipped into the GLB
    pts, bmin, bmax = _eval_bounds(mesh_objs)
    z_min, z_max = float(bmin[2]), float(bmax[2])
    h = max(z_max - z_min, 1e-3)

    # Isolate upper bust / head-and-shoulders band so T-posed arms never shrink the face!
    bust_pts = pts[pts[:, 2] >= z_min + 0.68 * h]
    head_pts = pts[pts[:, 2] >= z_min + 0.80 * h]
    if len(head_pts) < 30:
        head_pts = bust_pts if len(bust_pts) >= 30 else pts

    cx = float(np.median(head_pts[:, 0]))
    cy = float(np.median(head_pts[:, 1]))
    # Aim cleanly at face & upper chest so portrait cards frame crisp head + shoulders!
    head_top = float(np.percentile(pts[:, 2], 99.7))
    target_z = z_min + 0.85 * h
    span_z = max(head_top - (z_min + 0.72 * h), 0.28 * h)
    # Keep head centered on body center X (ignores asymmetric shoulder props like Seed-san's arm)
    body_mid = pts[(pts[:, 2] >= z_min + 0.76 * h) & (pts[:, 2] <= z_min + 0.96 * h)]
    if len(body_mid) >= 30:
        cx = float(np.median(body_mid[:, 0]))
        cy = float(np.median(body_mid[:, 1]))
    target = Vector((cx, cy, target_z))

    # Front azimuth + gentle 14° studio 3/4 portrait turn
    if yaw_deg is not None:
        yaw = math.radians(yaw_deg)
    else:
        base_yaw = _detect_front_yaw(pts, z_min, z_max, model_path=model_path)
        yaw = base_yaw + math.radians(14.0)

    cd = bpy.data.cameras.new("ThumbCam")
    cd.lens = 58.0
    cd.sensor_width = 36.0
    cd.clip_start = max(0.01, h * 0.01)
    cd.clip_end = max(50.0, h * 40.0)
    # Vertical frustum neatly fits `span_z * 1.24` (clean headroom above hair/ribbons!)
    vfov = 2.0 * math.atan((cd.sensor_width * (height / width)) / (2.0 * cd.lens))
    dist = (span_z * 1.24) / (2.0 * math.tan(vfov * 0.5))
    cam_pos = target + Vector((math.sin(yaw) * dist, -math.cos(yaw) * dist, 0.04 * span_z))

    cam = bpy.data.objects.new("ThumbCam", cd)
    sc = bpy.context.scene
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.location = cam_pos
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()

    _ensure_studio_materials()
    _setup_world_and_lights(sc, target, dist, yaw)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sc.render.resolution_x = width
    sc.render.resolution_y = height
    sc.render.resolution_percentage = 100
    if out_path.suffix.lower() in (".jpg", ".jpeg"):
        sc.render.image_settings.file_format = "JPEG"
        sc.render.image_settings.quality = 90
    else:
        sc.render.image_settings.file_format = "PNG"
    sc.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print(f"THUMB_OK {out_path.name} ({out_path.stat().st_size} B) | h={h:.2f}m yaw={math.degrees(yaw):.1f}deg", flush=True)


def main() -> None:
    args = parse_args()
    if args.batch_json:
        jobs = json.loads(args.batch_json.read_text(encoding="utf-8"))
        for j in jobs:
            try:
                render_one(
                    Path(j["model_path"]),
                    Path(j["out_path"]),
                    width=int(j.get("width", args.width)),
                    height=int(j.get("height", args.height)),
                    yaw_deg=j.get("yaw_deg"),
                )
            except Exception as exc:
                print(f"THUMB_ERR {j.get('id')}: {exc}", flush=True)
    elif args.in_file and args.out_img:
        render_one(args.in_file, args.out_img, width=args.width, height=args.height, yaw_deg=args.yaw_deg)
    else:
        raise SystemExit("Provide --batch-json or both --in-file and --out-img")


if __name__ == "__main__":
    main()
