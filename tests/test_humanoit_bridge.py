"""Tests for bidirectional `mlx-gnm` <-> `Humanoit` bridge and external GLB/VRM avatar store."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest

from mlx_gnm.mocap.editor import GNMBodyMotionAsset
from mlx_gnm.mocap.external_avatars import ExternalAvatarStore, inspect_glb_metadata
from mlx_gnm.mocap.humanoit_bridge import (
    ARKIT_51_NAMES,
    GNM_TO_METAHUMAN,
    HUMANOIT_REQUIRED_BONES,
    export_humanoit_body_glb,
    export_humanoit_face_csv,
    export_humanoit_pack,
    get_openxr_names,
    load_humanoit_face_calibration,
    openxr68_to_arkit51,
)
from mlx_gnm.shape import GNMShapeMLX

DEFAULT_ASSET = Path(__file__).resolve().parents[1] / "outputs" / "gnm_ecosystem_demo" / "motion_gnm_body.npz"
HUMANOIT_ROOT = Path(os.environ.get("HUMANOIT_ROOT", str(Path.home() / "projects" / "humanoit")))
HUMANOIT_PREVIEW_ROOT = Path(os.environ.get("HUMANOIT_PREVIEW_ROOT", str(Path.home() / "HumanoitPreview")))


def _load_short_asset(n_frames: int = 12) -> GNMBodyMotionAsset:
    asset = GNMBodyMotionAsset.load(DEFAULT_ASSET)
    short = asset.copy()
    short.rotations = asset.rotations[:n_frames].copy()
    short.translation = asset.translation[:n_frames].copy()
    short.expression = asset.expression[:n_frames].copy()
    return short


def test_gnm_to_metahuman_covers_all_64_joints_and_required_bones() -> None:
    body = GNMShapeMLX.from_default_body()
    assert len(body.joint_names) == 64
    for jn in body.joint_names:
        assert jn in GNM_TO_METAHUMAN, f"Missing mapping for GNM joint {jn}"
    mapped = set(GNM_TO_METAHUMAN.values())
    assert len(mapped) == 64, "Bone mapping must be 1:1 with no duplicate target names"
    for req in HUMANOIT_REQUIRED_BONES:
        assert req in mapped, f"Missing Humanoit required bone {req}"


def test_openxr68_to_arkit51_bounds_and_order() -> None:
    oxr_names = get_openxr_names()
    assert len(oxr_names) == 68
    rng = np.random.default_rng(7)
    raw = rng.uniform(-0.2, 1.3, size=(5, 68)).astype(np.float32)
    ak = openxr68_to_arkit51(raw, oxr_names)
    assert ak.shape == (5, 51)
    assert ak.dtype == np.float32
    assert float(ak.min()) >= 0.0
    assert float(ak.max()) <= 1.0
    assert len(ARKIT_51_NAMES) == 51
    assert ARKIT_51_NAMES[0] == "eyeBlinkLeft"
    assert ARKIT_51_NAMES[-1] == "tongueOut"


def test_export_humanoit_body_glb_lightweight_and_metahuman_named(tmp_path: Path) -> None:
    asset = _load_short_asset(12)
    out = tmp_path / "body_test.glb"
    export_humanoit_body_glb(asset, out)
    assert out.exists()
    data = out.read_bytes()
    assert len(data) < 2 * 1024 * 1024, "Minimal-mesh motion GLB should stay compact"
    magic, version, _ = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and version == 2
    chunk_len, chunk_type = struct.unpack_from("<II", data, 12)
    assert chunk_type == 0x4E4F534A
    gltf = json.loads(data[20 : 20 + chunk_len].decode("utf-8"))
    node_names = {n.get("name") for n in gltf["nodes"]}
    for req in HUMANOIT_REQUIRED_BONES:
        assert req in node_names
    assert len(gltf["skins"][0]["joints"]) == 64
    assert len(gltf["animations"][0]["channels"]) == 65  # 1 root translation + 64 joint rotations
    # Verify inspect_glb_metadata classifies it cleanly as Humanoit · UE5
    info = inspect_glb_metadata(out)
    assert info["rig_profile"] == "Humanoit · UE5"
    assert info["joint_count"] == 64


def test_export_humanoit_face_csv_validated_by_real_humanoit_parser(tmp_path: Path) -> None:
    raw_controls, _, is_official = load_humanoit_face_calibration()
    assert len(raw_controls) > 10
    rng = np.random.default_rng(42)
    fake_ak = np.clip(rng.uniform(0.0, 0.85, size=(15, 51)), 0.0, 1.0).astype(np.float32)
    csv_path = tmp_path / "face_test.csv"
    export_humanoit_face_csv(np.zeros((15, 383), dtype=np.float32), 30.0, csv_path, arkit_51=fake_ak)
    assert csv_path.exists()

    model_json = HUMANOIT_PREVIEW_ROOT / "PrivateAssets" / "CharacterRuntime" / "model.json"
    if is_official and (HUMANOIT_ROOT / "src" / "motion" / "sequences.js").is_file() and model_json.is_file():
        # Run Humanoit's actual `faceCSV()` parser via Node.js!
        seq_uri = (HUMANOIT_ROOT / "src" / "motion" / "sequences.js").as_uri()
        js_code = (
            "import fs from 'node:fs';"
            f"import {{faceCSV}} from {json.dumps(seq_uri)};"
            f"const m = JSON.parse(fs.readFileSync({json.dumps(str(model_json))},'utf8'));"
            f"const txt = fs.readFileSync({json.dumps(str(csv_path))},'utf8');"
            "const res = faceCSV(txt, m.portrait.rawControls, 'test.csv');"
            "console.log(JSON.stringify({frames: res.face.frames, fps: Math.round(res.face.fps)}));"
        )
        proc = subprocess.run(["node", "--input-type=module", "-e", js_code], capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            parsed = json.loads(proc.stdout.strip().splitlines()[-1])
            assert parsed["frames"] == 15
            assert parsed["fps"] == 30
        else:
            # Skip only if Node cannot import browser-only transitive modules
            assert "ERR_MODULE_NOT_FOUND" in proc.stderr or "Cannot find module" in proc.stderr, proc.stderr


def test_export_humanoit_pack_zip_and_local_dir(tmp_path: Path) -> None:
    asset = _load_short_asset(8)
    zip_out = tmp_path / "pack.zip"
    exports_root = tmp_path / "exports"
    fake_ak = np.zeros((8, 51), dtype=np.float32)
    fake_ak[:, 17] = 0.5  # jawOpen
    zp, local_dir = export_humanoit_pack(
        asset, zip_out, "demo_dance", arkit_51=fake_ak, save_local_dir=True, exports_root=exports_root
    )
    assert zp.exists() and local_dir is not None and local_dir.is_dir()
    with zipfile.ZipFile(zp, "r") as zf:
        names = set(zf.namelist())
    assert "demo_dance_humanoit_body.glb" in names
    assert "demo_dance_humanoit_face.csv" in names
    assert "README_HUMANOIT.txt" in names
    assert (local_dir / "demo_dance_humanoit_body.glb").exists()
    assert (local_dir / "demo_dance_humanoit_face.csv").exists()


def test_external_avatar_store_upload_list_delete(tmp_path: Path) -> None:
    store = ExternalAvatarStore(tmp_path / "avatars")
    asset = _load_short_asset(4)
    glb_path = tmp_path / "hum_char.glb"
    export_humanoit_body_glb(asset, glb_path)
    raw = glb_path.read_bytes()

    meta = store.save_uploaded_glb(raw, "MyHero.glb", name="Humanoit 测试女主")
    assert meta["render_mode"] == "glb"
    assert meta["category"] == "humanoit"
    assert meta["rig_profile"] == "Humanoit · UE5"
    assert meta["joint_count"] == 64

    listed = store.list_external_avatars()
    assert any(a["id"] == meta["id"] for a in listed)
    assert store.get_model_path(meta["id"]) is not None

    # Hot-scan drop directory
    drop_file = store.humanoit_drop_dir / "DroppedAvatar.glb"
    drop_file.write_bytes(raw)
    listed2 = store.list_external_avatars()
    assert any(a["category"] == "humanoit" and a.get("from_drop_dir") for a in listed2)

    store.delete_avatar(meta["id"])
    assert not store.has_avatar(meta["id"])

    with pytest.raises(ValueError):
        store.save_uploaded_glb(b"not a glb file", "bad.glb")

    with pytest.raises(ValueError):
        store.import_from_url("ftp://example.com/model.glb")


def test_inspect_vrm1_springbone_and_expressions_metadata(tmp_path: Path) -> None:
    gltf = {
        "asset": {"version": "2.0"},
        "nodes": [{"name": "Hips"}, {"name": "Hair0"}, {"name": "Hair1"}],
        "skins": [{"joints": [0, 1, 2]}],
        "meshes": [{"extras": {"targetNames": ["aa", "blinkLeft", "blinkRight", "happy"]}}],
        "extensions": {
            "VRMC_vrm": {
                "expressions": {"preset": {"aa": {}, "blinkLeft": {}, "blinkRight": {}, "happy": {}, "angry": {}}}
            },
            "VRMC_springBone": {
                "springs": [{"name": "Tail", "joints": [{"node": 1}, {"node": 2}]}],
                "colliders": [{"node": 0, "shape": {"sphere": {"offset": [0, 0, 0], "radius": 0.1}}}],
            },
        },
    }
    jb = json.dumps(gltf).encode("utf-8")
    pad = (-len(jb)) % 4
    jb_padded = jb + b" " * pad
    hdr = struct.pack("<III", 0x46546C67, 2, 20 + len(jb_padded))
    chdr = struct.pack("<II", len(jb_padded), 0x4E4F534A)
    vrm = tmp_path / "sample_vrm1.vrm"
    vrm.write_bytes(hdr + chdr + jb_padded)
    info = inspect_glb_metadata(vrm)
    assert info["is_vrm"] is True
    assert info["rig_profile"] == "VRM 二次元"
    assert info["has_vrm_expressions"] is True
    assert info["spring_bone_count"] == 1
    assert info["morph_target_count"] == 4


def test_upgrade_vrm_to_arkit51_synthesizes_51_sparse_morphs(tmp_path: Path) -> None:
    import sys

    tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from upgrade_vrm_arkit51 import _write_glb, upgrade_vrm_to_arkit51

    # Build a minimal valid synthetic VRM 1.0 with Face (32 verts) + 15 coarse morph targets
    rng = np.random.default_rng(7)
    pos = np.column_stack([
        rng.uniform(-0.06, 0.06, 32),
        rng.uniform(1.42, 1.54, 32),
        rng.uniform(0.06, 0.11, 32),
    ]).astype(np.float32)
    pos[0] = [0.0, 1.450, 0.105]   # upper lip sample
    pos[1] = [0.0, 1.442, 0.105]   # lower lip sample
    pos[2] = [0.038, 1.500, 0.090]  # left eye sample
    pos[3] = [-0.038, 1.500, 0.090]  # right eye sample

    orig_names = ["aa", "angry", "blink", "blinkLeft", "blinkRight", "ee", "happy", "ih", "laugh", "oh", "ou", "relaxed", "sad", "smile", "surprised"]
    bin_data = bytearray(pos.tobytes())
    bvs = [{"buffer": 0, "byteOffset": 0, "byteLength": len(bin_data)}]
    accs = [{
        "bufferView": 0, "componentType": 5126, "count": 32, "type": "VEC3",
        "min": pos.min(axis=0).tolist(), "max": pos.max(axis=0).tolist(),
    }]
    targets = []
    for nm in orig_names:
        dp = np.zeros_like(pos)
        if nm == "aa":
            dp[0, 1] = +0.004
            dp[1, 1] = -0.010
        elif nm == "blinkLeft":
            dp[2, 1] = -0.015
        elif nm == "blinkRight":
            dp[3, 1] = -0.015
        else:
            dp[:, 1] = 0.003
        off = len(bin_data)
        bin_data += dp.tobytes()
        bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(dp.tobytes())})
        accs.append({
            "bufferView": len(bvs) - 1, "componentType": 5126, "count": 32, "type": "VEC3",
            "min": dp.min(axis=0).tolist(), "max": dp.max(axis=0).tolist(),
        })
        targets.append({"POSITION": len(accs) - 1})

    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(bin_data)}],
        "bufferViews": bvs,
        "accessors": accs,
        "nodes": [{"name": "Face", "mesh": 0}],
        "meshes": [{"name": "Face", "extras": {"targetNames": orig_names}, "primitives": [{"attributes": {"POSITION": 0}, "targets": targets}]}],
        "extensions": {"VRMC_vrm": {"expressions": {"preset": {}}}},
    }
    in_vrm = tmp_path / "mini_vrm1.vrm"
    out_vrm = tmp_path / "mini_vrm1_51.vrm"
    _write_glb(in_vrm, gltf, bin_data)

    res = upgrade_vrm_to_arkit51(in_vrm, out_vrm)
    assert res["active_51"] >= 45
    info = inspect_glb_metadata(out_vrm)
    assert info["morph_target_count"] == 51
    assert info["has_arkit_morphs"] is True
    assert info["has_vrm_expressions"] is True
    # Regression guard: Three.js r134 GLTFLoader requires every morph accessor to define bufferView or sparse
    from upgrade_vrm_arkit51 import _read_glb
    g_out, _ = _read_glb(out_vrm)
    for tgt in g_out["meshes"][0]["primitives"][0]["targets"]:
        acc = g_out["accessors"][tgt["POSITION"]]
        assert "bufferView" in acc or "sparse" in acc
