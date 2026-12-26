"""Headless Blender 5.x Cycles Metal GPU renderer for GNM Body (37K native quads).

Usage:
    blender --background --python mlx_gnm/mocap/blender_gnm_render.py -- --job /path/to/job.json

Supports:
  - Native quad topology (`37,000` quads) + Catmull-Clark SUBSURF L1
  - Studio gallery matte plaster clay shader (sculptural AO + micro-grain + AgX High Contrast)
  - Per-mesh custom linear plaster albedo colors (ideal for multi-layer post-edit showcases)
  - Camera-matched framing AND auto-framed multi-angle orbit views (`orbit_degrees`)
  - ControlNet-ready camera-space `normal` and normalized `depth` AOV/shader passes
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


LOOK_CANDIDATES = (
    "AgX - High Contrast",
    "AgX - Medium High Contrast",
    "AgX - Medium Contrast",
    "AgX - Base Contrast",
    "None",
)


def _argv_after_dd() -> list[str]:
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1 :]
    return []


def parse_args() -> Path:
    args = _argv_after_dd()
    job = None
    for i, token in enumerate(args):
        if token == "--job" and i + 1 < len(args):
            job = Path(args[i + 1])
    if job is None:
        raise SystemExit("Usage: blender --background --python blender_gnm_render.py -- --job job.json")
    return job


def enable_metal() -> None:
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs is None:
        return
    cprefs = prefs.preferences
    try:
        cprefs.compute_device_type = "METAL"
        cprefs.get_devices()
        for device in cprefs.devices:
            device.use = device.type == "METAL"
    except Exception as exc:
        print(f"METAL_SETUP_WARN {exc}", flush=True)


def apply_color_management(scene: bpy.types.Scene, pass_mode: str) -> str:
    if pass_mode in ("normal", "depth"):
        scene.view_settings.view_transform = "Raw"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
        scene.view_settings.gamma = 1.0
        return "Raw"
    scene.view_settings.view_transform = "AgX"
    chosen = "None"
    for look in LOOK_CANDIDATES:
        try:
            scene.view_settings.look = look
            chosen = look
            break
        except Exception:
            continue
    scene.view_settings.exposure = 0.05
    scene.view_settings.gamma = 1.0
    return chosen


def reset_scene(samples: int, pass_mode: str) -> str:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = 1 if pass_mode in ("normal", "depth") else int(samples)
    scene.cycles.use_adaptive_sampling = pass_mode == "clay"
    scene.cycles.use_denoising = pass_mode == "clay"
    scene.render.use_persistent_data = True
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.resolution_percentage = 100
    enable_metal()
    look = apply_color_management(scene, pass_mode)
    world = bpy.data.worlds.new("GNMStudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.0, 0.0, 0.0, 0.0)
        bg.inputs[1].default_value = 0.0
    print(
        f"GNM_RENDER_FLAGS engine={scene.render.engine} pass={pass_mode} "
        f"samples={scene.cycles.samples} view={scene.view_settings.view_transform} look={look}",
        flush=True,
    )
    return look


def make_clay_material(name: str, color: tuple[float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 12
    ao.inputs["Distance"].default_value = 0.22
    ao.inputs["Color"].default_value = (color[0], color[1], color[2], 1.0)

    ao_ramp = nt.nodes.new("ShaderNodeValToRGB")
    ao_ramp.color_ramp.elements[0].position = 0.16
    ao_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ao_ramp.color_ramp.elements[1].position = 0.88
    ao_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(ao.outputs["AO"], ao_ramp.inputs["Fac"])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 0.72
    mix.inputs[6].default_value = (color[0], color[1], color[2], 1.0)
    nt.links.new(ao_ramp.outputs["Color"], mix.inputs[7])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 180.0
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.65
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.055
    bump.inputs["Distance"].default_value = 0.002
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    if "Normal" in bsdf.inputs:
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    if "Roughness" in bsdf.inputs:
        r_map = nt.nodes.new("ShaderNodeMapRange")
        r_map.inputs["From Min"].default_value = 0.25
        r_map.inputs["From Max"].default_value = 0.75
        r_map.inputs["To Min"].default_value = 0.62
        r_map.inputs["To Max"].default_value = 0.78
        nt.links.new(noise.outputs["Fac"], r_map.inputs["Value"])
        nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.28
    elif "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = 0.28
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.03
    return mat


def make_normal_material(name: str = "ControlNormal") -> bpy.types.Material:
    """Camera-space shading normal mapped cleanly to [0, 1] RGB (ControlNet Normal ready)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    vec_xform = nt.nodes.new("ShaderNodeVectorTransform")
    vec_xform.vector_type = "NORMAL"
    vec_xform.convert_from = "WORLD"
    vec_xform.convert_to = "CAMERA"
    scale_add = nt.nodes.new("ShaderNodeVectorMath")
    scale_add.operation = "MULTIPLY_ADD"
    # In Cycles camera space, camera-facing normals point toward -Z; flip Z so ControlNet gets RGB(128,128,255).
    scale_add.inputs[1].default_value = (0.5, 0.5, -0.5)
    scale_add.inputs[2].default_value = (0.5, 0.5, 0.5)
    nt.links.new(geom.outputs["Normal"], vec_xform.inputs["Vector"])
    nt.links.new(vec_xform.outputs["Vector"], scale_add.inputs[0])
    nt.links.new(scale_add.outputs["Vector"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_depth_material(name: str = "ControlDepth", z_near: float = 1.0, z_far: float = 4.0) -> bpy.types.Material:
    """Normalized inverse camera depth (white=near, black=far, ControlNet Depth ready)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    cam_data = nt.nodes.new("ShaderNodeCameraData")
    mrange = nt.nodes.new("ShaderNodeMapRange")
    mrange.clamp = True
    mrange.inputs["From Min"].default_value = float(z_near)
    mrange.inputs["From Max"].default_value = float(z_far)
    mrange.inputs["To Min"].default_value = 1.0
    mrange.inputs["To Max"].default_value = 0.0
    comb = nt.nodes.new("ShaderNodeCombineColor")
    nt.links.new(cam_data.outputs["View Z Depth"], mrange.inputs["Value"])
    nt.links.new(mrange.outputs["Result"], comb.inputs["Red"])
    nt.links.new(mrange.outputs["Result"], comb.inputs["Green"])
    nt.links.new(mrange.outputs["Result"], comb.inputs["Blue"])
    nt.links.new(comb.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def _look_at_y_up(location, look_at) -> Matrix:
    loc = Vector(location)
    forward = Vector(look_at) - loc
    if forward.length < 1e-6:
        return Matrix.Identity(3)
    forward.normalize()
    world_up = Vector((0.0, 1.0, 0.0))
    if abs(forward.dot(world_up)) > 0.999:
        world_up = Vector((0.0, 0.0, 1.0))
    right = forward.cross(world_up).normalized()
    up = right.cross(forward).normalized()
    return Matrix((
        (right.x, up.x, -forward.x),
        (right.y, up.y, -forward.y),
        (right.z, up.z, -forward.z),
    ))


def setup_camera(job: dict) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("GNMCam")
    cam_data.sensor_fit = job.get("sensor_fit", "VERTICAL")
    cam_data.angle = float(job.get("camera_angle", 0.72))
    cam_data.clip_start = 0.01
    cam_data.clip_end = 1000.0
    cam = bpy.data.objects.new("GNMCam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    bpy.context.scene.render.resolution_x = int(job["width"])
    bpy.context.scene.render.resolution_y = int(job["height"])
    return cam


def place_camera(cam: bpy.types.Object, location, look_at) -> None:
    cam.location = Vector(location)
    cam.rotation_euler = _look_at_y_up(location, look_at).to_euler()


def add_area_light(name: str, energy: float, size: float, color: tuple[float, float, float]) -> bpy.types.Object:
    light_data = bpy.data.lights.new(name=name, type="AREA")
    light_data.energy = energy
    light_data.size = size
    light_data.shape = "DISK"
    light_data.color = color
    light = bpy.data.objects.new(name, light_data)
    bpy.context.scene.collection.objects.link(light)
    return light


def aim_light(light: bpy.types.Object, location, look_at) -> None:
    light.location = Vector(location)
    light.rotation_euler = _look_at_y_up(location, look_at).to_euler()


def setup_four_lights() -> dict[str, bpy.types.Object]:
    return {
        "key": add_area_light("Key", 88.0, 0.72, (1.0, 0.97, 0.93)),
        "fill": add_area_light("Fill", 11.0, 2.50, (0.84, 0.91, 1.0)),
        "rim_l": add_area_light("RimL", 46.0, 0.62, (0.90, 0.95, 1.0)),
        "rim_r": add_area_light("RimR", 36.0, 0.62, (1.0, 0.95, 0.88)),
    }


def place_four_lights(lights: dict[str, bpy.types.Object], center: Vector, radius: float) -> None:
    r = max(float(radius), 0.35)
    scale = r * r
    aim_light(lights["key"], center + Vector((2.25 * r, 1.55 * r, 0.95 * r)), center)
    aim_light(lights["fill"], center + Vector((-2.15 * r, 0.20 * r, 1.25 * r)), center)
    aim_light(lights["rim_l"], center + Vector((-1.40 * r, 0.95 * r, -1.25 * r)), center)
    aim_light(lights["rim_r"], center + Vector((1.40 * r, -0.40 * r, -1.25 * r)), center)
    lights["key"].data.energy = 88.0 * scale
    lights["fill"].data.energy = 11.0 * scale
    lights["rim_l"].data.energy = 46.0 * scale
    lights["rim_r"].data.energy = 36.0 * scale
    lights["key"].data.size = 0.72 * r
    lights["fill"].data.size = 2.50 * r
    lights["rim_l"].data.size = 0.62 * r
    lights["rim_r"].data.size = 0.62 * r
    if hasattr(lights["key"].data, "spread"):
        lights["key"].data.spread = math.radians(78.0)
    if hasattr(lights["rim_l"].data, "spread"):
        lights["rim_l"].data.spread = math.radians(92.0)
    if hasattr(lights["rim_r"].data, "spread"):
        lights["rim_r"].data.spread = math.radians(92.0)


def mesh_from_arrays(name: str, vertices: np.ndarray, faces: np.ndarray, material, subsurf_levels: int = 1) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(map(float, v)) for v in vertices], [], [tuple(map(int, f)) for f in faces])
    mesh.update()
    mesh.shade_smooth()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(material)
    if subsurf_levels > 0:
        mod = obj.modifiers.new(name="GNMSubsurf", type="SUBSURF")
        mod.levels = int(subsurf_levels)
        mod.render_levels = int(subsurf_levels)
    return obj


def update_mesh_vertices(obj: bpy.types.Object, vertices: np.ndarray) -> None:
    coords = np.asarray(vertices, dtype=np.float32).reshape(-1)
    if obj.data.vertices and len(obj.data.vertices) * 3 == coords.size:
        obj.data.vertices.foreach_set("co", coords)
        obj.data.update()
    else:
        raise RuntimeError("Vertex count changed; persistent mesh update requires stable topology")


def mesh_center_radius(objects: list[bpy.types.Object]) -> tuple[Vector, float]:
    centers, radii = [], []
    for obj in objects:
        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        center = sum(corners, Vector((0.0, 0.0, 0.0))) / 8.0
        radius = max((c - center).length for c in corners)
        centers.append(center)
        radii.append(radius)
    if not centers:
        return Vector((0.0, 0.0, -2.5)), 1.0
    return sum(centers, Vector((0.0, 0.0, 0.0))) / len(centers), max(radii)


def render_job(job_path: Path) -> None:
    job = json.loads(job_path.read_text())
    pass_mode = str(job.get("pass_mode", "clay"))
    subsurf = int(job.get("subsurf_levels", 1))
    reset_scene(int(job.get("samples", 12)), pass_mode)
    cam = setup_camera(job)
    lights = setup_four_lights() if pass_mode == "clay" else {}
    faces = np.load(job["faces_path"])
    out_dir = Path(job["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    materials: dict[tuple, bpy.types.Material] = {}

    def get_material(color_rgb: list[float] | None) -> bpy.types.Material:
        if pass_mode == "normal":
            key = ("normal",)
            if key not in materials:
                materials[key] = make_normal_material()
            return materials[key]
        if pass_mode == "depth":
            z_near = float(job.get("depth_near", 1.2))
            z_far = float(job.get("depth_far", 3.8))
            key = ("depth", z_near, z_far)
            if key not in materials:
                materials[key] = make_depth_material(z_near=z_near, z_far=z_far)
            return materials[key]
        c = tuple(round(float(x), 4) for x in (color_rgb or [0.54, 0.52, 0.49]))
        if c not in materials:
            materials[c] = make_clay_material(f"Plaster_{len(materials)}", c)
        return materials[c]

    objects: dict[int, bpy.types.Object] = {}
    default_loc = job.get("camera_location", [0.0, 0.85, 3.0])
    default_look = job.get("camera_look_at", [0.0, 0.85, 0.0])

    for frame in job["frames"]:
        live_ids = []
        for mesh_info in frame["meshes"]:
            track_id = int(mesh_info["track_id"])
            verts = np.load(mesh_info["vertices_path"])
            mat = get_material(mesh_info.get("color"))
            if track_id not in objects:
                objects[track_id] = mesh_from_arrays(f"GNMBody_{track_id}", verts, faces, mat, subsurf_levels=subsurf)
            else:
                update_mesh_vertices(objects[track_id], verts)
                if objects[track_id].data.materials[0] != mat:
                    objects[track_id].data.materials[0] = mat
            objects[track_id].hide_render = False
            live_ids.append(track_id)
        for tid, obj in objects.items():
            if tid not in live_ids:
                obj.hide_render = True

        center, radius = mesh_center_radius([objects[i] for i in live_ids])
        if lights:
            place_four_lights(lights, center, radius)

        cam_loc = frame.get("camera_location", default_loc)
        cam_look = frame.get("camera_look_at", default_look)
        if frame.get("orbit_degrees") is not None:
            yaw = np.deg2rad(float(frame["orbit_degrees"]))
            elev = float(frame.get("orbit_elevation", 0.04))
            margin = float(frame.get("orbit_margin", 1.32))
            fov = max(float(cam.data.angle), 0.2)
            dist = max(radius / np.tan(fov / 2.0) * margin, radius * 2.2, 1.2)
            cam_loc = [
                float(center.x + dist * np.sin(yaw)),
                float(center.y + elev * dist),
                float(center.z + dist * np.cos(yaw)),
            ]
            cam_look = [float(center.x), float(center.y), float(center.z)]
        place_camera(cam, cam_loc, cam_look)

        out_name = frame.get("output_name") or f"frame_{int(frame['index']):06d}.png"
        out_path = out_dir / out_name
        bpy.context.scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        print(f"RENDERED {out_path}", flush=True)


if __name__ == "__main__":
    render_job(parse_args())
