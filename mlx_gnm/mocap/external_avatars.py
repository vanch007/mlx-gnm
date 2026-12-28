"""External textured `.glb` / `.vrm` & Humanoit Game Rig character library for `mlx-gnm-studio`.

Supports:
  - 3 built-in open-source textured 3D characters (`Michelle.glb`, `AliciaSolid_vrm-0.51.vrm`, `Soldier.glb`).
  - Zero-restart hot-scanning of Humanoit exports dropped into `outputs/studio_avatars/humanoit_drop/`.
  - Fast pure-Python glTF 2.0 binary header parsing (<2 ms) for rig profile, joint & morph counts.
  - Upload/delete management persisted in `outputs/studio_avatars/external/registry.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

MAX_GLB_UPLOAD_BYTES = 150 * 1024 * 1024
ALLOWED_MODEL_EXTS = {".glb", ".vrm"}
THUMB_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "tools" / "render_avatar_thumbs.py"

BUILTIN_EXTERNAL_SPECS: list[dict[str, str]] = [
    {
        "id": "ext_michelle",
        "name": "写实舞者 · Michelle",
        "filename": "Michelle.glb",
        "url": "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/Michelle.glb",
        "note": "Mixamo 写实贴图角色（含皮肤与服装贴图）",
    },
    {
        "id": "ext_alicia",
        "name": "二次元少女 · Alicia",
        "filename": "AliciaSolid_vrm-0.51.vrm",
        "url": "https://raw.githubusercontent.com/vrm-c/UniVRM/master/Tests/Models/Alicia_vrm-0.51/AliciaSolid_vrm-0.51.vrm",
        "note": "UniVRM 官方二次元贴图角色（含 60 路表情）",
    },
    {
        "id": "ext_soldier",
        "name": "战术特工 · Soldier",
        "filename": "Soldier.glb",
        "url": "https://raw.githubusercontent.com/mrdoob/three.js/r134/examples/models/gltf/Soldier.glb",
        "note": "Three.js 官方 PBR 贴图战术角色",
    },
    {
        "id": "ext_hvgirl",
        "name": "暗夜武姬 · HVGirl",
        "filename": "HVGirl.glb",
        "url": "https://raw.githubusercontent.com/BabylonJS/Assets/master/meshes/HVGirl.glb",
        "note": "Babylon.js 官方风格化女性战斗角色",
    },
    {
        "id": "ext_xbot",
        "name": "未来机甲 · Xbot",
        "filename": "Xbot.glb",
        "url": "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/Xbot.glb",
        "note": "Three.js / Mixamo 科幻机甲人体模型",
    },
    {
        "id": "ext_seedsan",
        "name": "官方看板娘 · Seed-san",
        "filename": "Seed-san.vrm",
        "url": "https://raw.githubusercontent.com/vrm-c/vrm-specification/master/samples/Seed-san/vrm/Seed-san.vrm",
        "note": "VRM Consortium 官方标准示例角色",
    },
    {
        "id": "ext_vroid_a",
        "name": "学院少女 · Avatar A",
        "filename": "AvatarSample_A.vrm",
        "url": "https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/stable/AvatarSample_A.vrm",
        "note": "VRoid Studio CC0 官方稳定版少女",
    },
    {
        "id": "ext_vroid_b",
        "name": "元气萌妹 · Avatar B",
        "filename": "AvatarSample_B.vrm",
        "url": "https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/stable/AvatarSample_B.vrm",
        "note": "VRoid Studio CC0 官方稳定版萌妹",
    },
    {
        "id": "ext_vroid_c",
        "name": "二次元少年 · Avatar C",
        "filename": "AvatarSample_C.vrm",
        "url": "https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/stable/AvatarSample_C.vrm",
        "note": "VRoid Studio CC0 官方稳定版少年",
    },
]

_ARKIT_HINTS = {"jawOpen", "eyeBlinkLeft", "eyeBlinkRight", "mouthSmileLeft", "mouthSmileRight", "browInnerUp"}


def _slug_id(stem: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem.lower()).strip("_")
    return clean[:32] or "model"


def inspect_glb_metadata(path: Path) -> dict[str, Any]:
    """Parse glTF 2.0 `.glb` / `.vrm` binary JSON chunk without loading textures or meshes."""
    data = path.read_bytes()
    if len(data) < 20:
        raise ValueError(f"File too small to be a valid GLB/VRM: {path.name}")
    magic, version, total_len = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError(f"Invalid glTF 2.0 binary header in {path.name}")
    if total_len > len(data) + 4:
        raise ValueError(f"Truncated GLB/VRM file: {path.name}")
    chunk_len, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != 0x4E4F534A or 20 + chunk_len > len(data):
        raise ValueError(f"Missing glTF JSON chunk in {path.name}")
    gltf = json.loads(data[20 : 20 + chunk_len].decode("utf-8"))

    nodes = gltf.get("nodes") or []
    node_names = {str(n.get("name", "")) for n in nodes if isinstance(n, dict)}
    skins = gltf.get("skins") or []
    joint_count = max((int(len(s.get("joints") or [])) for s in skins), default=0)
    extensions = gltf.get("extensions") or {}
    extras = ((gltf.get("scenes") or [{}])[0].get("extras") or {}) if gltf.get("scenes") else {}

    # Detect morph targets & ARKit compatibility
    morph_names: set[str] = set()
    max_morphs = 0
    for mesh in gltf.get("meshes") or []:
        m_extras = mesh.get("extras") or {}
        for tname in m_extras.get("targetNames") or []:
            morph_names.add(str(tname))
        for prim in mesh.get("primitives") or []:
            targets = prim.get("targets") or []
            max_morphs = max(max_morphs, len(targets))
            p_extras = prim.get("extras") or {}
            for tname in p_extras.get("targetNames") or []:
                morph_names.add(str(tname))
    has_arkit = len(morph_names & _ARKIT_HINTS) >= 2

    # Detect rig ecosystem
    is_humanoit = (
        "ultrahuman" in extras
        or (isinstance(gltf.get("asset"), dict) and "humanoit" in str(gltf["asset"].get("generator", "")).lower())
        or ("pelvis" in node_names and "upperarm_l" in node_names and "thigh_l" in node_names)
    )
    if "VRM" in extensions or "VRMC_vrm" in extensions:
        rig_profile = "VRM 二次元"
    elif is_humanoit and "pelvis" in node_names and "upperarm_l" in node_names:
        rig_profile = "Humanoit · UE5"
    elif "mixamorigHips" in node_names or any(n.startswith("mixamorig") for n in node_names):
        rig_profile = "Mixamo / Humanoit"
    elif "LeftUpperArm" in node_names and "Hips" in node_names:
        rig_profile = "Godot / Humanoit"
    elif "Hips" in node_names and ("LeftArm" in node_names or "LeftUpLeg" in node_names):
        rig_profile = "Humanoid GLB"
    else:
        rig_profile = "Generic GLB"

    return {
        "rig_profile": rig_profile,
        "joint_count": joint_count,
        "morph_target_count": int(max(max_morphs, len(morph_names))),
        "has_arkit_morphs": bool(has_arkit),
        "has_vrm_expressions": bool(
            len(((extensions.get("VRMC_vrm") or {}).get("expressions") or {}).get("preset") or {}) >= 4
            or len((((extensions.get("VRM") or {}).get("blendShapeMaster") or {}).get("blendShapeGroups") or [])) >= 4
        ),
        "spring_bone_count": int(
            len((extensions.get("VRMC_springBone") or {}).get("springs") or [])
            or len((((extensions.get("VRM") or {}).get("secondaryAnimation") or {}).get("boneGroups") or []))
        ),
        "is_vrm": bool("VRM" in extensions or "VRMC_vrm" in extensions),
        "file_mb": round(len(data) / (1024.0 * 1024.0), 2),
    }


class ExternalAvatarStore:
    """Manages cached built-in GLB/VRM presets, user uploads, and Humanoit drop folder."""

    def __init__(self, avatars_dir: Path) -> None:
        self.avatars_dir = Path(avatars_dir)
        self.external_dir = self.avatars_dir / "external"
        self.thumbs_dir = self.external_dir / "thumbs"
        self.humanoit_drop_dir = self.avatars_dir / "humanoit_drop"
        self.gs_avatars_dir = self.avatars_dir / "gs_avatars"
        self.registry_path = self.external_dir / "registry.json"
        self.external_dir.mkdir(parents=True, exist_ok=True)
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)
        self.humanoit_drop_dir.mkdir(parents=True, exist_ok=True)
        self.gs_avatars_dir.mkdir(parents=True, exist_ok=True)

    def _load_registry(self) -> list[dict[str, Any]]:
        if not self.registry_path.is_file():
            return []
        try:
            items = json.loads(self.registry_path.read_text(encoding="utf-8"))
            return items if isinstance(items, list) else []
        except Exception:
            return []

    def _save_registry(self, items: list[dict[str, Any]]) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")

    def ensure_builtins(self, force: bool = False) -> list[dict[str, Any]]:
        """Download & register the 3 open-source textured GLB/VRM presets if missing."""
        registry = self._load_registry()
        by_id = {it["id"]: it for it in registry if isinstance(it, dict) and "id" in it}
        results: list[dict[str, Any]] = []

        for spec in BUILTIN_EXTERNAL_SPECS:
            aid = spec["id"]
            dst = self.external_dir / spec["filename"]
            if force or not dst.exists() or dst.stat().st_size < 10240:
                print(f"[external_avatars] Downloading {spec['name']} -> {dst.name} ...", flush=True)
                req = urllib.request.Request(spec["url"], headers={"User-Agent": "mlx-gnm-studio/1.0"})
                with urllib.request.urlopen(req, timeout=90) as resp:
                    payload = resp.read()
                tmp = dst.with_suffix(dst.suffix + ".tmp")
                tmp.write_bytes(payload)
                tmp.replace(dst)
            meta_info = inspect_glb_metadata(dst)
            entry = {
                "id": aid,
                "name": spec["name"],
                "filename": spec["filename"],
                "category": "external_glb",
                "render_mode": "glb",
                "builtin": True,
                "note": spec["note"],
                "model_url": f"/api/avatars/external/{aid}/model",
                "created_at": by_id.get(aid, {}).get("created_at") or int(time.time()),
                **meta_info,
            }
            by_id[aid] = entry
            results.append(entry)

        # Preserve user uploads after builtins
        merged = list(results)
        builtin_ids = {s["id"] for s in BUILTIN_EXTERNAL_SPECS}
        for it in registry:
            if it.get("id") not in builtin_ids:
                merged.append(it)
        self._save_registry(merged)
        return results

    def _scan_humanoit_drop(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        if not self.humanoit_drop_dir.is_dir():
            return items
        for fp in sorted(self.humanoit_drop_dir.iterdir()):
            if not fp.is_file() or fp.suffix.lower() not in ALLOWED_MODEL_EXTS:
                continue
            aid = f"hdrop_{_slug_id(fp.stem)}"
            try:
                info = inspect_glb_metadata(fp)
            except Exception:
                continue
            tp = self.get_thumb_path(aid)
            items.append({
                "id": aid,
                "name": f"Humanoit · {fp.stem}",
                "filename": fp.name,
                "category": "humanoit",
                "render_mode": "glb",
                "builtin": False,
                "from_drop_dir": True,
                "model_url": f"/api/avatars/external/{aid}/model",
                "has_thumb": tp is not None,
                "thumb_url": f"/api/avatars/external/{aid}/thumb?t={int(tp.stat().st_mtime)}" if tp else "",
                "created_at": int(fp.stat().st_mtime),
                **info,
            })
        return items

    def _inspect_ply_header(self, path: Path) -> dict[str, Any]:
        """Parse ASCII header of a binary 3DGS `.ply` in <1 ms for splat count and SH degree."""
        count = 0
        f_rest = 0
        with path.open("rb") as fh:
            for _ in range(120):
                line = fh.readline().decode("ascii", errors="ignore").strip()
                if line.startswith("element vertex "):
                    count = int(line.split()[-1])
                elif line.startswith("property ") and "f_rest_" in line:
                    f_rest += 1
                elif line == "end_header":
                    break
        sh_deg = {0: 0, 9: 1, 24: 2, 45: 3}.get(f_rest, 0)
        has_face_rig = path.with_suffix(".face_rig.npz").is_file()
        return {
            "rig_profile": f"3DGS · SH{sh_deg} MLX",
            "joint_count": 22,
            "morph_target_count": 383 if has_face_rig else 0,
            "splat_count": count,
            "sh_degree": sh_deg,
            "has_face_rig": has_face_rig,
            "has_arkit_morphs": False,
            "is_vrm": False,
            "file_mb": round(path.stat().st_size / (1024.0 * 1024.0), 2),
        }

    def _scan_gs_avatars(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        if not self.gs_avatars_dir.is_dir():
            return items
        for fp in sorted(self.gs_avatars_dir.iterdir()):
            if not fp.is_file() or fp.suffix.lower() != ".ply":
                continue
            aid = f"gs_{_slug_id(fp.stem)}"
            try:
                info = self._inspect_ply_header(fp)
            except Exception:
                continue
            tp = self.get_thumb_path(aid)
            items.append({
                "id": aid,
                "name": f"3DGS · {fp.stem}",
                "filename": fp.name,
                "category": "gs3d",
                "render_mode": "gs3d",
                "builtin": False,
                "from_gs_dir": True,
                "model_url": f"/api/avatars/external/{aid}/model",
                "has_thumb": tp is not None,
                "thumb_url": f"/api/avatars/external/{aid}/thumb?t={int(tp.stat().st_mtime)}" if tp else "",
                "created_at": int(fp.stat().st_mtime),
                **info,
            })
        return items

    def list_external_avatars(self) -> list[dict[str, Any]]:
        """Return 3DGS avatars, Humanoit drop-dir models, uploaded GLBs, then built-in presets."""
        gs_items = self._scan_gs_avatars()
        drops = self._scan_humanoit_drop()
        registry = self._load_registry()
        uploads: list[dict[str, Any]] = []
        builtins: list[dict[str, Any]] = []
        for it in registry:
            fp = self.external_dir / str(it.get("filename", ""))
            if not fp.is_file():
                continue
            tp = self.get_thumb_path(str(it["id"]))
            rec = {
                **it,
                "render_mode": "glb",
                "model_url": f"/api/avatars/external/{it['id']}/model",
                "has_thumb": tp is not None,
                "thumb_url": f"/api/avatars/external/{it['id']}/thumb?t={int(tp.stat().st_mtime)}" if tp else "",
            }
            if it.get("builtin"):
                builtins.append(rec)
            else:
                uploads.append(rec)
        return gs_items + drops + uploads + builtins

    def save_uploaded_glb(
        self,
        data: bytes,
        filename: str,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Validate, store, inspect, and register a user-uploaded `.glb` / `.vrm` file."""
        if not data:
            raise ValueError("空文件：请选择有效的 .glb 或 .vrm 模型。")
        if len(data) > MAX_GLB_UPLOAD_BYTES:
            raise ValueError(f"模型超过大小上限 ({MAX_GLB_UPLOAD_BYTES // (1024 * 1024)} MB)。")
        ext = Path(filename or "model.glb").suffix.lower()
        if ext not in ALLOWED_MODEL_EXTS:
            raise ValueError("仅支持 .glb 或 .vrm 格式。")
        stem = _slug_id(Path(filename).stem)
        ts = int(time.time())
        aid = f"ext_{stem}_{ts}"
        dst_name = f"{aid}{ext}"
        dst = self.external_dir / dst_name
        dst.write_bytes(data)
        try:
            info = inspect_glb_metadata(dst)
        except Exception:
            dst.unlink(missing_ok=True)
            raise
        is_hum = "humanoit" in info["rig_profile"].lower() or "humanoit" in (name or "").lower()
        entry = {
            "id": aid,
            "name": (name or Path(filename).stem).strip()[:48] or stem,
            "filename": dst_name,
            "category": "humanoit" if is_hum else "external_glb",
            "render_mode": "glb",
            "builtin": False,
            "model_url": f"/api/avatars/external/{aid}/model",
            "created_at": ts,
            **info,
        }
        registry = self._load_registry()
        registry.append(entry)
        self._save_registry(registry)
        self.render_thumb(aid, dst)
        return entry

    def import_from_url(self, url: str, name: str | None = None) -> dict[str, Any]:
        """Download a `.glb` or `.vrm` directly from an HTTP(S) URL and register it."""
        clean_url = str(url or "").strip()
        if not clean_url.startswith(("http://", "https://")):
            raise ValueError("仅支持 http:// 或 https:// 开头的 .glb / .vrm 链接。")
        url_path = clean_url.split("?", 1)[0].split("#", 1)[0]
        fname = Path(url_path).name or "remote_model.glb"
        ext = Path(fname).suffix.lower()
        if ext not in ALLOWED_MODEL_EXTS:
            # Allow dynamic avatar endpoints (e.g. RPM URLs) to default to .glb and validate by magic header
            fname = f"{Path(fname).stem or 'remote_model'}.glb"
        req = urllib.request.Request(clean_url, headers={"User-Agent": "mlx-gnm-studio/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            content_len = resp.headers.get("Content-Length")
            if content_len and int(content_len) > MAX_GLB_UPLOAD_BYTES:
                raise ValueError(f"远程模型超过大小上限 ({MAX_GLB_UPLOAD_BYTES // (1024 * 1024)} MB)。")
            chunks: list[bytes] = []
            total = 0
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                total += len(buf)
                if total > MAX_GLB_UPLOAD_BYTES:
                    raise ValueError(f"远程模型超过大小上限 ({MAX_GLB_UPLOAD_BYTES // (1024 * 1024)} MB)。")
                chunks.append(buf)
        return self.save_uploaded_glb(b"".join(chunks), fname, name=name or Path(fname).stem)

    def get_model_path(self, avatar_id: str) -> Path | None:
        if not avatar_id:
            return None
        if avatar_id.startswith("gs_"):
            if self.gs_avatars_dir.is_dir():
                for fp in self.gs_avatars_dir.iterdir():
                    if fp.is_file() and fp.suffix.lower() == ".ply":
                        if f"gs_{_slug_id(fp.stem)}" == avatar_id:
                            return fp
            return None
        if avatar_id.startswith("hdrop_"):
            for fp in self.humanoit_drop_dir.iterdir():
                if fp.is_file() and fp.suffix.lower() in ALLOWED_MODEL_EXTS:
                    if f"hdrop_{_slug_id(fp.stem)}" == avatar_id:
                        return fp
            return None
        for it in self._load_registry():
            if it.get("id") == avatar_id:
                fp = self.external_dir / str(it.get("filename", ""))
                return fp if fp.is_file() else None
        return None

    def get_thumb_path(self, avatar_id: str) -> Path | None:
        if not avatar_id:
            return None
        if avatar_id.startswith("gs_"):
            mp = self.get_model_path(avatar_id)
            if mp is not None:
                for ext in (".jpg", ".png"):
                    cand = mp.with_suffix(ext)
                    if cand.is_file() and cand.stat().st_size > 256:
                        return cand
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "", str(avatar_id))
        if not safe:
            return None
        for ext in (".jpg", ".png"):
            cand = self.thumbs_dir / f"{safe}{ext}"
            if cand.is_file() and cand.stat().st_size > 256:
                return cand
        return None

    def render_thumb(self, avatar_id: str, model_path: Path) -> Path | None:
        """Best-effort Blender studio bust thumbnail generation for newly imported GLB/VRM models."""
        blender = shutil.which("blender") or ("/opt/homebrew/bin/blender" if Path("/opt/homebrew/bin/blender").is_file() else None)
        if not blender or not THUMB_SCRIPT_PATH.is_file() or not model_path.is_file():
            return None
        out = self.thumbs_dir / f"{avatar_id}.jpg"
        try:
            subprocess.run(
                [blender, "--background", "--python", str(THUMB_SCRIPT_PATH), "--", "--in-file", str(model_path), "--out-img", str(out)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=45,
                check=False,
            )
        except Exception:
            return None
        return out if out.is_file() and out.stat().st_size > 256 else None

    def has_avatar(self, avatar_id: str) -> bool:
        return self.get_model_path(avatar_id) is not None

    def delete_avatar(self, avatar_id: str) -> None:
        if avatar_id.startswith(("hdrop_", "gs_")):
            fp = self.get_model_path(avatar_id)
            if not fp:
                raise FileNotFoundError(f"未找到模型: {avatar_id}")
            fp.unlink(missing_ok=True)
            if avatar_id.startswith("gs_"):
                fp.with_suffix(".face_rig.npz").unlink(missing_ok=True)
            tp = self.get_thumb_path(avatar_id)
            if tp:
                tp.unlink(missing_ok=True)
            return
        registry = self._load_registry()
        target = next((it for it in registry if it.get("id") == avatar_id), None)
        if target is None:
            raise FileNotFoundError(f"未找到外部角色: {avatar_id}")
        if target.get("builtin"):
            raise ValueError("内置贴图角色不可删除。")
        fp = self.external_dir / str(target.get("filename", ""))
        fp.unlink(missing_ok=True)
        tp = self.get_thumb_path(avatar_id)
        if tp:
            tp.unlink(missing_ok=True)
        self._save_registry([it for it in registry if it.get("id") != avatar_id])


def main(argv: list[str] | None = None) -> int:
    default_dir = Path(__file__).resolve().parents[2] / "outputs" / "studio_avatars"
    p = argparse.ArgumentParser(description="Manage external GLB/VRM textured avatars for mlx-gnm-studio")
    p.add_argument("--avatars-dir", type=Path, default=default_dir)
    p.add_argument("--ensure-builtins", action="store_true", help="Download built-in GLB/VRM presets")
    p.add_argument("--force", action="store_true", help="Re-download built-in presets")
    args = p.parse_args(argv)
    store = ExternalAvatarStore(args.avatars_dir)
    if args.ensure_builtins:
        res = store.ensure_builtins(force=args.force)
        for item in res:
            print(
                f"  OK {item['id']:14s} | {item['rig_profile']:18s} | "
                f"{item['joint_count']:3d} bones | {item['morph_target_count']:2d} morphs | "
                f"{item['file_mb']:.2f} MB | {item['filename']}"
            )
    else:
        for item in store.list_external_avatars():
            print(json.dumps(item, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
