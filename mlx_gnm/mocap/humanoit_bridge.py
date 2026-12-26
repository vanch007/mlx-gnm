"""Bidirectional bridge between Pure-MLX `mlx-gnm` (`:8788`) and `Humanoit` (`:5848`).

Provides zero-invasion interoperability using Humanoit's native import/export protocols:
  - 64-joint GNM Body <-> MetaHuman/UE5 (`external.js` / `game.js`) bone mapping.
  - 383-dim GNM PCA -> 68-dim OpenXR -> 51-dim ARKit expression mapping.
  - Official Humanoit `portrait.expressions` (ARKit 51 -> 251 `rawControls`) calibration loader.
  - Compact MetaHuman-named motion `.glb` + Humanoit `faceCSV()`-compatible `.csv` + `.zip` pack export.
"""

from __future__ import annotations

import json
import os
import re
import threading
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from mlx_gnm.mocap.editor import GNMBodyMotionAsset
from mlx_gnm.mocap.exporters import export_glb
from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame

REPO_ROOT = Path(__file__).resolve().parents[2]
OPENXR_MODEL_DIR = REPO_ROOT / "artifacts" / "openxr_expression_mapper"
HUMANOIT_EXPORTS_DIR = REPO_ROOT / "outputs" / "humanoit_exports"
DEFAULT_HUMANOIT_PREVIEW_HOME = Path(
    os.environ.get("HUMANOIT_PREVIEW_HOME", str(Path.home() / "HumanoitPreview"))
)

# Exact 64-joint GNM Body -> MetaHuman/UE5 bone name mapping.
# Note: GNM `*_hand_{digit}_1` coordinates sit at the MCP knuckle (not metacarpal),
# so `_1/_2/_3` map directly to Humanoit `*_01/_02/_03` and `_4` maps to `*_tip`.
GNM_TO_METAHUMAN: dict[str, str] = {
    "hips": "pelvis",
    "spine_1": "spine_01",
    "spine_2": "spine_03",
    "spine_3": "spine_05",
    "neck": "neck_01",
    "head": "head",
    "left_eye": "left_eye",
    "right_eye": "right_eye",
    "left_shoulder": "clavicle_l",
    "left_arm": "upperarm_l",
    "left_elbow": "lowerarm_l",
    "left_hand": "hand_l",
    "right_shoulder": "clavicle_r",
    "right_arm": "upperarm_r",
    "right_elbow": "lowerarm_r",
    "right_hand": "hand_r",
    "left_leg": "thigh_l",
    "left_knee": "calf_l",
    "left_foot": "foot_l",
    "left_toe_base": "ball_l",
    "right_leg": "thigh_r",
    "right_knee": "calf_r",
    "right_foot": "foot_r",
    "right_toe_base": "ball_r",
}
for _side, _s in (("left", "l"), ("right", "r")):
    for _digit in ("thumb", "index", "middle", "ring", "pinky"):
        for _j in (1, 2, 3):
            GNM_TO_METAHUMAN[f"{_side}_hand_{_digit}_{_j}"] = f"{_digit}_0{_j}_{_s}"
        GNM_TO_METAHUMAN[f"{_side}_hand_{_digit}_4"] = f"{_digit}_tip_{_s}"

# Required bones checked by Humanoit's `src/motion/external.js` `readMotion()`.
HUMANOIT_REQUIRED_BONES: tuple[str, ...] = (
    "pelvis", "thigh_l", "thigh_r", "calf_l", "calf_r", "foot_l", "foot_r", "head",
)

# Fixed 51 ARKit expression order from Humanoit `src/character/expressions.js`.
ARKIT_51_NAMES: tuple[str, ...] = (
    "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft",
    "eyeLookUpLeft", "eyeSquintLeft", "eyeWideLeft", "eyeBlinkRight",
    "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight",
    "eyeSquintRight", "eyeWideRight", "jawForward", "jawLeft",
    "jawRight", "jawOpen", "mouthFunnel", "mouthPucker",
    "mouthLeft", "mouthRight", "mouthSmileLeft", "mouthSmileRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthStretchLeft", "mouthStretchRight", "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper", "mouthPressLeft", "mouthPressRight",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "noseSneerLeft", "noseSneerRight", "tongueOut",
)

# Declarative ARKit-51 -> OpenXR-68 source channel map (averaged when multiple channels listed).
_ARKIT_FROM_OPENXR: dict[str, tuple[str, ...]] = {
    "eyeBlinkLeft": ("eyes_closed_l",),
    "eyeLookDownLeft": ("eyes_look_down_l",),
    "eyeLookInLeft": ("eyes_look_right_l",),
    "eyeLookOutLeft": ("eyes_look_left_l",),
    "eyeLookUpLeft": ("eyes_look_up_l",),
    "eyeSquintLeft": ("lid_tightener_l",),
    "eyeWideLeft": ("upper_lid_raiser_l",),
    "eyeBlinkRight": ("eyes_closed_r",),
    "eyeLookDownRight": ("eyes_look_down_r",),
    "eyeLookInRight": ("eyes_look_left_r",),
    "eyeLookOutRight": ("eyes_look_right_r",),
    "eyeLookUpRight": ("eyes_look_up_r",),
    "eyeSquintRight": ("lid_tightener_r",),
    "eyeWideRight": ("upper_lid_raiser_r",),
    "jawForward": ("jaw_thrust",),
    "jawLeft": ("jaw_sideways_left",),
    "jawRight": ("jaw_sideways_right",),
    "jawOpen": ("jaw_drop",),
    "mouthFunnel": ("lip_funneler_lb", "lip_funneler_lt", "lip_funneler_rb", "lip_funneler_rt"),
    "mouthPucker": ("lip_pucker_l", "lip_pucker_r"),
    "mouthLeft": ("mouth_left",),
    "mouthRight": ("mouth_right",),
    "mouthSmileLeft": ("lip_corner_puller_l",),
    "mouthSmileRight": ("lip_corner_puller_r",),
    "mouthFrownLeft": ("lip_corner_depressor_l",),
    "mouthFrownRight": ("lip_corner_depressor_r",),
    "mouthDimpleLeft": ("dimpler_l",),
    "mouthDimpleRight": ("dimpler_r",),
    "mouthStretchLeft": ("lip_stretcher_l",),
    "mouthStretchRight": ("lip_stretcher_r",),
    "mouthRollLower": ("lip_suck_lb", "lip_suck_rb"),
    "mouthRollUpper": ("lip_suck_lt", "lip_suck_rt"),
    "mouthShrugLower": ("chin_raiser_b",),
    "mouthShrugUpper": ("chin_raiser_t",),
    "mouthPressLeft": ("lip_pressor_l",),
    "mouthPressRight": ("lip_pressor_r",),
    "mouthLowerDownLeft": ("lower_lip_depressor_l",),
    "mouthLowerDownRight": ("lower_lip_depressor_r",),
    "mouthUpperUpLeft": ("upper_lip_raiser_l",),
    "mouthUpperUpRight": ("upper_lip_raiser_r",),
    "browDownLeft": ("brow_lowerer_l",),
    "browDownRight": ("brow_lowerer_r",),
    "browInnerUp": ("inner_brow_raiser_l", "inner_brow_raiser_r"),
    "browOuterUpLeft": ("outer_brow_raiser_l",),
    "browOuterUpRight": ("outer_brow_raiser_r",),
    "cheekPuff": ("cheek_puff_l", "cheek_puff_r"),
    "cheekSquintLeft": ("cheek_raiser_l",),
    "cheekSquintRight": ("cheek_raiser_r",),
    "noseSneerLeft": ("nose_wrinkler_l",),
    "noseSneerRight": ("nose_wrinkler_r",),
    "tongueOut": ("tongue_out",),
}

# Minimal fallback ARKit -> MetaHuman `rawControls` table if local HumanoitPreview is absent.
_FALLBACK_ARKIT_TO_RAW: dict[str, list[tuple[str, float]]] = {
    "eyeBlinkLeft": [("eyeBlinkL", 1.0)],
    "eyeBlinkRight": [("eyeBlinkR", 1.0)],
    "eyeWideLeft": [("eyeWidenL", 1.0)],
    "eyeWideRight": [("eyeWidenR", 1.0)],
    "jawOpen": [("jawOpen", 1.0)],
    "mouthSmileLeft": [("mouthCornerPullL", 1.0)],
    "mouthSmileRight": [("mouthCornerPullR", 1.0)],
    "mouthFrownLeft": [("mouthCornerDepressL", 1.0)],
    "mouthFrownRight": [("mouthCornerDepressR", 1.0)],
    "browDownLeft": [("browDownL", 1.0)],
    "browDownRight": [("browDownR", 1.0)],
    "browInnerUp": [("browRaiseInL", 1.0), ("browRaiseInR", 1.0)],
    "browOuterUpLeft": [("browRaiseOuterL", 1.0)],
    "browOuterUpRight": [("browRaiseOuterR", 1.0)],
}

_MAPPER_LOCK = threading.Lock()
_MAPPER_INSTANCE: Any = None
_MAPPER_LOAD_TRIED = False


def _slugify(text: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", (text or "gnm_motion").strip()).strip("_")
    return clean[:48] or "gnm_motion"


@lru_cache(maxsize=1)
def get_openxr_names() -> tuple[str, ...]:
    meta_path = OPENXR_MODEL_DIR / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"OpenXR expression mapper metadata missing: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return tuple(meta["output_expression_names"])


@lru_cache(maxsize=1)
def _arkit_from_openxr_indices() -> tuple[tuple[int, ...], ...]:
    oxr_index = {name: i for i, name in enumerate(get_openxr_names())}
    rows: list[tuple[int, ...]] = []
    for ak in ARKIT_51_NAMES:
        srcs = _ARKIT_FROM_OPENXR[ak]
        rows.append(tuple(oxr_index[s] for s in srcs))
    return tuple(rows)


def openxr68_to_arkit51(
    oxr: np.ndarray,
    oxr_names: tuple[str, ...] | None = None,
) -> np.ndarray:
    """Convert `(..., 68)` OpenXR blendshape activations to `(..., 51)` ARKit in `[0, 1]`."""
    arr = np.asarray(oxr, dtype=np.float32)
    if arr.ndim < 1 or arr.shape[-1] != 68:
        raise ValueError(f"Expected OpenXR array shape (..., 68), got {arr.shape}")
    if oxr_names is None:
        idx_rows = _arkit_from_openxr_indices()
    else:
        oxr_map = {n: i for i, n in enumerate(oxr_names)}
        idx_rows = tuple(tuple(oxr_map[s] for s in _ARKIT_FROM_OPENXR[ak]) for ak in ARKIT_51_NAMES)

    lead = arr.shape[:-1]
    flat = np.nan_to_num(arr.reshape(-1, 68), nan=0.0, posinf=1.0, neginf=0.0)
    out = np.zeros((flat.shape[0], len(ARKIT_51_NAMES)), dtype=np.float32)
    for k, idxs in enumerate(idx_rows):
        if len(idxs) == 1:
            out[:, k] = flat[:, idxs[0]]
        else:
            out[:, k] = flat[:, idxs].mean(axis=1)
    np.clip(out, 0.0, 1.0, out=out)
    return out.reshape((*lead, len(ARKIT_51_NAMES)))


def load_openxr_mapper() -> Any | None:
    """Lazily instantiate the singleton Pure-MLX OpenXR expression mapper."""
    global _MAPPER_INSTANCE, _MAPPER_LOAD_TRIED
    with _MAPPER_LOCK:
        if _MAPPER_LOAD_TRIED:
            return _MAPPER_INSTANCE
        _MAPPER_LOAD_TRIED = True
        if not OPENXR_MODEL_DIR.is_dir():
            return None
        try:
            from mlx_gnm.models.openxr_mlx import OpenXRMapperMLX
            _MAPPER_INSTANCE = OpenXRMapperMLX.from_path(OPENXR_MODEL_DIR)
        except Exception:
            _MAPPER_INSTANCE = None
        return _MAPPER_INSTANCE


def expression_pca_to_arkit51(expr_383: np.ndarray) -> np.ndarray:
    """Convert `(T, 383)` GNM v4 PCA expression parameters to `(T, 51)` ARKit weights."""
    arr = np.asarray(expr_383, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    T = int(arr.shape[0])
    if T == 0 or arr.size == 0 or float(np.max(np.abs(arr))) < 1e-6:
        return np.zeros((T, len(ARKIT_51_NAMES)), dtype=np.float32)
    if arr.shape[1] != 383:
        raise ValueError(f"Expected expression shape (T, 383), got {arr.shape}")
    mapper = load_openxr_mapper()
    if mapper is None:
        return np.zeros((T, len(ARKIT_51_NAMES)), dtype=np.float32)
    oxr = mapper.pca_to_openxr(arr)
    return openxr68_to_arkit51(oxr, mapper.output_expression_names)


@lru_cache(maxsize=1)
def load_humanoit_face_calibration(preview_home: str | None = None) -> tuple[list[str], dict[str, list[tuple[str, float]]], bool]:
    """Load official Humanoit `portrait.rawControls` + `portrait.expressions` calibration.

    Returns `(raw_controls, arkit_to_raw_weights, is_official_calibration)`.
    """
    base = Path(preview_home) if preview_home else DEFAULT_HUMANOIT_PREVIEW_HOME
    model_json = base / "PrivateAssets" / "CharacterRuntime" / "model.json"
    if model_json.is_file():
        try:
            data = json.loads(model_json.read_text(encoding="utf-8"))
            portrait = data.get("portrait") or {}
            raw_controls = list(portrait.get("rawControls") or [])
            expr_map = portrait.get("expressions") or {}
            if raw_controls and expr_map:
                mapping: dict[str, list[tuple[str, float]]] = {}
                for ak_name, pairs in expr_map.items():
                    resolved: list[tuple[str, float]] = []
                    for idx, weight_int in pairs:
                        if 0 <= int(idx) < len(raw_controls):
                            resolved.append((raw_controls[int(idx)], float(weight_int) / 100000.0))
                    if resolved:
                        mapping[str(ak_name)] = resolved
                if mapping:
                    return raw_controls, mapping, True
        except Exception:
            pass
    fallback_raw = sorted({rc for items in _FALLBACK_ARKIT_TO_RAW.values() for rc, _ in items})
    return fallback_raw, _FALLBACK_ARKIT_TO_RAW, False


def export_humanoit_face_csv(
    expr_383: np.ndarray,
    fps: float,
    out_path: str | Path,
    *,
    arkit_51: np.ndarray | None = None,
) -> Path:
    """Export Humanoit `faceCSV()`-compatible CSV (strictly validated by `src/motion/sequences.js`)."""
    if arkit_51 is None:
        arkit_51 = expression_pca_to_arkit51(expr_383)
    arkit_arr = np.asarray(arkit_51, dtype=np.float32)
    if arkit_arr.ndim != 2 or arkit_arr.shape[1] != len(ARKIT_51_NAMES):
        raise ValueError(f"Expected ARKit array shape (T, 51), got {arkit_arr.shape}")
    T = int(arkit_arr.shape[0])
    if T < 2:
        raise ValueError("Humanoit face CSV requires at least 2 frames.")
    fps_val = max(float(fps), 1e-3)

    _, ak_to_raw, _ = load_humanoit_face_calibration()
    # Collect deterministic unique raw control columns covered by ARKit 51
    raw_cols: list[str] = []
    seen: set[str] = set()
    for ak_name in ARKIT_51_NAMES:
        for rc_name, _ in ak_to_raw.get(ak_name, ()):
            if rc_name not in seen:
                seen.add(rc_name)
                raw_cols.append(rc_name)
    col_idx = {c: i for i, c in enumerate(raw_cols)}
    mat = np.zeros((T, len(raw_cols)), dtype=np.float32)
    for ak_i, ak_name in enumerate(ARKIT_51_NAMES):
        vals = np.clip(np.nan_to_num(arkit_arr[:, ak_i], nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        for rc_name, w in ak_to_raw.get(ak_name, ()):
            ci = col_idx[rc_name]
            mat[:, ci] = np.maximum(mat[:, ci], vals * float(w))
    np.clip(mat, 0.0, 1.0, out=mat)

    lines = ["time," + ",".join(raw_cols)]
    for f in range(T):
        t_str = "0" if f == 0 else f"{f / fps_val:.6f}"
        row_vals = ",".join(f"{float(v):.5f}" if v >= 1e-5 else "0" for v in mat[f])
        lines.append(f"{t_str},{row_vals}")

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def export_humanoit_body_glb(
    asset: GNMBodyMotionAsset,
    out_path: str | Path,
    body: GNMShapeMLX | None = None,
    *,
    center_and_ground: bool = True,
) -> Path:
    """Export lightweight MetaHuman-named 64-bone skeletal animation `.glb` for Humanoit `readMotion()`."""
    if body is None:
        body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame(asset.rotation_frame))
    return export_glb(
        asset,
        out_path,
        body=body,
        center_and_ground=center_and_ground,
        joint_name_override=GNM_TO_METAHUMAN,
        minimal_mesh=True,
    )


def _readme_text(project_name: str, body_name: str, face_name: str, num_frames: int, fps: float) -> str:
    return (
        f"mlx-gnm -> Humanoit 动捕导入包 / Motion Pack\n"
        f"项目 / Project: {project_name}\n"
        f"帧数 / Frames: {num_frames} @ {fps:.2f} fps ({num_frames / max(fps, 1e-3):.2f} s)\n"
        f"包含文件 / Files:\n"
        f"  1. {body_name}  (64 骨 MetaHuman/UE5 命名身体动画, Y-up 米制 A-pose)\n"
        f"  2. {face_name}  (51 路 ARKit -> Humanoit 251 通道官方标定面部曲线)\n"
        f"\n"
        f"导入步骤 (3 步):\n"
        f"  1. 打开本地 Humanoit 编辑器: http://localhost:5848\n"
        f"  2. 在右侧 Pose -> Rigging 中生成或确认角色绑定 (Create Rig)\n"
        f"  3. 进入 Pose -> Motion -> Creator sequences:\n"
        f"     - Body animation 切换 Specific -> Import GLB or FBX -> 选择 {body_name}\n"
        f"     - Face animation 切换 Specific -> Import face CSV -> 选择 {face_name}\n"
        f"  4. 点击播放即可享受 Humanoit SSS 皮肤 + 真实发丝 + 实时布料物理！\n"
        f"\n"
        f"反向导出带贴图角色回 mlx-gnm Studio (http://127.0.0.1:8788):\n"
        f"  在 Humanoit 中导出 Game Rig (.glb, Mixamo / UE5 / Godot 均可),\n"
        f"  上传到 mlx-gnm Studio 角色库「+ 导入 Humanoit / GLB」或直接放入:\n"
        f"  outputs/studio_avatars/humanoit_drop/\n"
    )


def export_humanoit_pack(
    asset: GNMBodyMotionAsset,
    out_zip_path: str | Path,
    project_slug: str,
    body: GNMShapeMLX | None = None,
    *,
    arkit_51: np.ndarray | None = None,
    save_local_dir: bool = True,
    exports_root: Path | None = None,
) -> tuple[Path, Path | None]:
    """Build Humanoit `.zip` pack (`body.glb` + `face.csv` + `README`) and optionally persist locally."""
    if body is None:
        body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame(asset.rotation_frame))
    slug = _slugify(project_slug)
    body_name = f"{slug}_humanoit_body.glb"
    face_name = f"{slug}_humanoit_face.csv"
    readme_name = "README_HUMANOIT.txt"

    zip_p = Path(out_zip_path)
    zip_p.parent.mkdir(parents=True, exist_ok=True)

    local_dir: Path | None = None
    if save_local_dir:
        root = exports_root or HUMANOIT_EXPORTS_DIR
        local_dir = root / slug
        local_dir.mkdir(parents=True, exist_ok=True)
        body_path = local_dir / body_name
        face_path = local_dir / face_name
        readme_path = local_dir / readme_name
    else:
        body_path = zip_p.parent / body_name
        face_path = zip_p.parent / face_name
        readme_path = zip_p.parent / readme_name

    export_humanoit_body_glb(asset, body_path, body=body)
    export_humanoit_face_csv(asset.expression, asset.fps, face_path, arkit_51=arkit_51)
    readme_path.write_text(
        _readme_text(project_slug or slug, body_name, face_name, asset.num_frames, asset.fps),
        encoding="utf-8",
    )

    with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(body_path, arcname=body_name)
        zf.write(face_path, arcname=face_name)
        zf.write(readme_path, arcname=readme_name)

    return zip_p, local_dir


def build_motion_rig_header_and_arrays(
    tfs_np: np.ndarray,
    j_bind_np: np.ndarray,
    arkit_w: np.ndarray,
    *,
    joint_names: list[str],
    joint_parents: list[int],
    fps: float,
    floor_y: float,
    stage_cx: float,
    stage_cz: float,
    lock_root_xz: bool,
    mlx_ms: float,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Compute hemisphere-continuous world quaternions & aligned joint positions for GLB/VRM driving."""
    from scipy.spatial.transform import Rotation

    world_pos = tfs_np[:, :, :3, 3].copy()
    world_mats = tfs_np[:, :, :3, :3]
    T, J = world_pos.shape[0], world_pos.shape[1]
    world_quats = (
        Rotation.from_matrix(world_mats.reshape(-1, 3, 3))
        .as_quat()
        .reshape(T, J, 4)
        .astype(np.float32)
    )
    for j in range(J):
        dots = np.sum(world_quats[1:, j] * world_quats[:-1, j], axis=1)
        flips = np.cumsum(dots < 0.0) % 2
        world_quats[1:, j][flips == 1] *= -1.0

    bind_aligned = j_bind_np.copy()
    bind_aligned[:, 1] -= floor_y
    if lock_root_xz:
        cx = world_pos[:, 0:1, 0]
        cz = world_pos[:, 0:1, 2]
        world_pos[:, :, 0] -= cx
        world_pos[:, :, 2] -= cz
    else:
        world_pos[:, :, 0] -= stage_cx
        world_pos[:, :, 2] -= stage_cz
        bind_aligned[:, 0] -= stage_cx
        bind_aligned[:, 2] -= stage_cz
    world_pos[:, :, 1] -= floor_y

    src_hips_y = float(bind_aligned[0, 1])
    src_leg_h = max(0.2, float(j_bind_np[0, 1] - min(j_bind_np[58, 1], j_bind_np[62, 1])))
    src_height = float(max(1.0, j_bind_np[:, 1].max() - j_bind_np[:, 1].min() + 0.14))

    wq_f32 = np.ascontiguousarray(world_quats, dtype=np.float32)
    wp_f32 = np.ascontiguousarray(world_pos, dtype=np.float32)
    ak_f32 = np.ascontiguousarray(arkit_w, dtype=np.float32)
    header = {
        "num_frames": int(T),
        "fps": float(fps),
        "num_joints": int(J),
        "joint_names": list(joint_names),
        "joint_parents": list(joint_parents),
        "bind_joints": [[float(x) for x in row] for row in bind_aligned],
        "arkit_names": list(ARKIT_51_NAMES),
        "hips_bind_y": src_hips_y,
        "source_leg_h": src_leg_h,
        "source_height": src_height,
        "world_pos_byte_offset": int(wq_f32.nbytes),
        "arkit_byte_offset": int(wq_f32.nbytes + wp_f32.nbytes),
        "mlx_ms": round(float(mlx_ms), 1),
    }
    return header, wq_f32, wp_f32, ak_f32
