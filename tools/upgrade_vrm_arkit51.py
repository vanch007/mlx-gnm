#!/usr/bin/env python3
"""Upgrade VRM 1.0 anime avatars from coarse 15-preset morphs to full 51-channel ARKit micro-expressions.

Hybrid Authored-Decoupling + Localized 3D Anatomical Field Pipeline:
  1. Preserves 100% of VRM 1.0 textures, MToon/Unlit materials, 72-243 bones, and VRMC_springBone physics.
  2. Self-discovers exact facial anatomy per model from its own authored `aa` (exact upper vs lower lip split),
     `blinkLeft`/`blinkRight` (exact L/R eyelid meshes), `LeftIris`/`RightIris` (eye centers & radii), and
     `BrowOverHair` (exact L/R brow bounds).
  3. Decouples authored whole-face presets (`angry`, `sad`, `surprised`, `happy`, `smile`, `ih/ee/oh/ou`) into
     clean unilateral Left/Right and Brow/Eye/Mouth channels using smooth C^2 spatial masks so original anime
     silhouettes stay 100% intact.
  4. Synthesizes all remaining ARKit-51 channels (asymmetric smirks, single brow raise, jaw L/R/fwd, lip roll/press/
     shrug/upper-up/lower-down, cheek puff, nose sneer, eyelid gaze-follow, tongueOut) in lockstep across
     `Face` (`FaceSkin` + `Outline`), `FaceParts` (lashes/lines), `BrowOverHair`, and `LeftIris`/`RightIris`.
  5. Writes compact sparse glTF 2.0 POSITION-only morph accessors (8 simultaneous WebGL2 morphs in Three.js r134)
     and re-maps `VRMC_vrm.expressions.preset` cleanly into the 51 ARKit targets for universal VRM compatibility.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlx_gnm.mocap.humanoit_bridge import ARKIT_51_NAMES

_CT_TO_NP = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_TO_COMPS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


def _sstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0 if abs(e1 - e0) > 1e-8 else 1e-8), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _gauss3(pts: np.ndarray, center: np.ndarray, sigma: tuple[float, float, float]) -> np.ndarray:
    d = (pts - center[None, :]) / np.asarray(sigma, dtype=np.float32)[None, :]
    return np.exp(-0.5 * np.sum(d * d, axis=1)).astype(np.float32)


def _read_glb(path: Path) -> tuple[dict[str, Any], bytearray]:
    raw = path.read_bytes()
    if len(raw) < 28:
        raise ValueError(f"Not a valid GLB/VRM: {path}")
    magic, version, _ = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError(f"Invalid glTF 2.0 header: {path}")
    jlen, jtype = struct.unpack_from("<II", raw, 12)
    if jtype != 0x4E4F534A:
        raise ValueError(f"Missing JSON chunk: {path}")
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_off = 20 + jlen
    if bin_off + 8 <= len(raw):
        blen, btype = struct.unpack_from("<II", raw, bin_off)
        if btype != 0x004E4942:
            raise ValueError(f"Unexpected second chunk type: {hex(btype)}")
        bin_data = bytearray(raw[bin_off + 8 : bin_off + 8 + blen])
    else:
        bin_data = bytearray()
    return gltf, bin_data


def _write_glb(path: Path, gltf: dict[str, Any], bin_data: bytearray) -> None:
    while len(bin_data) % 4 != 0:
        bin_data.append(0)
    if gltf.get("buffers"):
        gltf["buffers"][0]["byteLength"] = len(bin_data)
    jb = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    jpad = (-len(jb)) % 4
    jb_padded = jb + b" " * jpad
    total_len = 12 + 8 + len(jb_padded) + 8 + len(bin_data)
    out = bytearray()
    out += struct.pack("<III", 0x46546C67, 2, total_len)
    out += struct.pack("<II", len(jb_padded), 0x4E4F534A)
    out += jb_padded
    out += struct.pack("<II", len(bin_data), 0x004E4942)
    out += bin_data
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(out)
    tmp.replace(path)


def _read_accessor(gltf: dict[str, Any], bin_data: bytearray, idx: int) -> np.ndarray:
    acc = gltf["accessors"][idx]
    cnt = int(acc["count"])
    comp_n = _TYPE_TO_COMPS[acc["type"]]
    dt = _CT_TO_NP[int(acc["componentType"])]
    if "bufferView" in acc:
        bv = gltf["bufferViews"][acc["bufferView"]]
        off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        stride = int(bv.get("byteStride", 0))
        item_sz = np.dtype(dt).itemsize * comp_n
        if stride and stride != item_sz:
            raw = np.frombuffer(bin_data, dtype=np.uint8, count=cnt * stride, offset=off).reshape(cnt, stride)
            arr = np.frombuffer(np.ascontiguousarray(raw[:, :item_sz]).tobytes(), dtype=dt).reshape(cnt, comp_n).copy()
        else:
            arr = np.frombuffer(bin_data, dtype=dt, count=cnt * comp_n, offset=off).copy()
            arr = arr.reshape(cnt, comp_n) if comp_n > 1 else arr
    else:
        arr = np.zeros((cnt, comp_n) if comp_n > 1 else (cnt,), dtype=dt)
    if "sparse" in acc:
        sp = acc["sparse"]
        sc = int(sp["count"])
        ibv = gltf["bufferViews"][sp["indices"]["bufferView"]]
        ioff = int(ibv.get("byteOffset", 0)) + int(sp["indices"].get("byteOffset", 0))
        idt = _CT_TO_NP[int(sp["indices"]["componentType"])]
        sidx = np.frombuffer(bin_data, dtype=idt, count=sc, offset=ioff)
        vbv = gltf["bufferViews"][sp["values"]["bufferView"]]
        voff = int(vbv.get("byteOffset", 0)) + int(sp["values"].get("byteOffset", 0))
        sval = np.frombuffer(bin_data, dtype=dt, count=sc * comp_n, offset=voff)
        sval = sval.reshape(sc, comp_n) if comp_n > 1 else sval
        arr[sidx] = sval
    return arr


def _append_sparse_vec3_accessor(
    gltf: dict[str, Any],
    bin_data: bytearray,
    delta: np.ndarray,
    eps: float = 2e-5,
) -> int:
    """Append a compact glTF 2.0 sparse VEC3 float32 morph target accessor."""
    delta = np.asarray(delta, dtype=np.float32)
    N = int(delta.shape[0])
    mag = np.linalg.norm(delta, axis=1)
    nz = np.nonzero(mag > eps)[0]
    acc: dict[str, Any] = {
        "componentType": 5126,
        "count": N,
        "type": "VEC3",
        "min": [float(delta[:, 0].min()), float(delta[:, 1].min()), float(delta[:, 2].min())],
        "max": [float(delta[:, 0].max()), float(delta[:, 1].max()), float(delta[:, 2].max())],
    }
    # Three.js r134 GLTFLoader returns `null` if an accessor has neither `bufferView` nor `sparse`.
    # Emit a tiny 1-entry zero sparse record (16 bytes) whenever a target has 0 active vertices!
    if len(nz) == 0:
        nz = np.array([0], dtype=np.int64)

    use_u16 = N <= 65535
    idx_arr = nz.astype(np.uint16 if use_u16 else np.uint32)
    val_arr = np.ascontiguousarray(delta[nz], dtype=np.float32)

    while len(bin_data) % 4 != 0:
        bin_data.append(0)
    idx_off = len(bin_data)
    idx_bytes = idx_arr.tobytes()
    bin_data += idx_bytes
    idx_bv = len(gltf["bufferViews"])
    gltf["bufferViews"].append({"buffer": 0, "byteOffset": idx_off, "byteLength": len(idx_bytes)})

    while len(bin_data) % 4 != 0:
        bin_data.append(0)
    val_off = len(bin_data)
    val_bytes = val_arr.tobytes()
    bin_data += val_bytes
    val_bv = len(gltf["bufferViews"])
    gltf["bufferViews"].append({"buffer": 0, "byteOffset": val_off, "byteLength": len(val_bytes)})

    acc["sparse"] = {
        "count": int(len(nz)),
        "indices": {"bufferView": idx_bv, "byteOffset": 0, "componentType": 5123 if use_u16 else 5125},
        "values": {"bufferView": val_bv, "byteOffset": 0},
    }
    acc_idx = len(gltf["accessors"])
    gltf["accessors"].append(acc)
    return acc_idx


def _extract_primitive_morphs(
    gltf: dict[str, Any],
    bin_data: bytearray,
    mesh: dict[str, Any],
    prim: dict[str, Any],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    pos = _read_accessor(gltf, bin_data, prim["attributes"]["POSITION"]).astype(np.float32)
    tnames = (mesh.get("extras") or {}).get("targetNames") or (prim.get("extras") or {}).get("targetNames") or []
    morphs: dict[str, np.ndarray] = {}
    for ti, tgt in enumerate(prim.get("targets") or []):
        if "POSITION" not in tgt:
            continue
        nm = str(tnames[ti]) if ti < len(tnames) else str(ti)
        morphs[nm.lower()] = _read_accessor(gltf, bin_data, tgt["POSITION"]).astype(np.float32)
    return pos, morphs


def _discover_face_landmarks(
    face_pos: np.ndarray,
    face_morphs: dict[str, np.ndarray],
    l_iris_pos: np.ndarray | None,
    r_iris_pos: np.ndarray | None,
    brow_pos: np.ndarray | None,
) -> dict[str, Any]:
    """Self-discover exact 3D facial anchors directly from the VRM's own authored geometry."""
    # 1) Exact eye centers & extents from LeftIris / RightIris (or blinkLeft/Right fallback)
    if l_iris_pos is not None and r_iris_pos is not None:
        eye_l = l_iris_pos.mean(axis=0).astype(np.float32)
        eye_r = r_iris_pos.mean(axis=0).astype(np.float32)
        eye_y = float(0.5 * (eye_l[1] + eye_r[1]))
        eye_h = float(0.5 * ((l_iris_pos[:, 1].max() - l_iris_pos[:, 1].min()) + (r_iris_pos[:, 1].max() - r_iris_pos[:, 1].min())))
        eye_w = float(0.5 * ((l_iris_pos[:, 0].max() - l_iris_pos[:, 0].min()) + (r_iris_pos[:, 0].max() - r_iris_pos[:, 0].min())))
        eye_x = float(0.5 * (abs(eye_l[0]) + abs(eye_r[0])))
        eye_z = float(0.5 * (eye_l[2] + eye_r[2]))
    else:
        eye_x, eye_y, eye_z, eye_w, eye_h = 0.038, 1.500, 0.088, 0.025, 0.030
        eye_l = np.array([+eye_x, eye_y, eye_z], dtype=np.float32)
        eye_r = np.array([-eye_x, eye_y, eye_z], dtype=np.float32)

    # 2) Exact mouth center, width, lip-seam Y, and jaw hinge from authored `aa`
    dp_aa = face_morphs.get("aa", np.zeros_like(face_pos))
    up_m = dp_aa[:, 1] > 0.0003
    dn_m = dp_aa[:, 1] < -0.0003
    if up_m.any() and dn_m.any():
        # Front-most lip vertices define exact external mouth opening & corners
        z_lip_thr = float(np.percentile(face_pos[up_m, 2], 45.0))
        up_front = face_pos[up_m & (face_pos[:, 2] >= z_lip_thr - 0.006)]
        dn_front = face_pos[dn_m & (face_pos[:, 2] >= z_lip_thr - 0.006)]
        mouth_y = float(0.5 * (np.percentile(up_front[:, 1], 15.0) + np.percentile(dn_front[:, 1], 85.0)))
        mouth_z = float(np.percentile(up_front[:, 2], 80.0))
        mouth_hw = float(max(0.014, np.percentile(np.abs(up_front[:, 0]), 95.0)))
    else:
        mouth_y = float(eye_y - 0.052)
        mouth_z = float(eye_z + 0.015)
        mouth_hw = 0.018

    chin_y = float(face_pos[:, 1].min())
    nose_y = float(mouth_y + 0.44 * (eye_y - mouth_y))
    nose_z = float(face_pos[:, 2].max())

    # 3) Exact brow Y & X bounds from BrowOverHair
    if brow_pos is not None and len(brow_pos) > 0:
        brow_y = float(np.median(brow_pos[:, 1]))
        brow_x_in = float(np.percentile(np.abs(brow_pos[:, 0]), 12.0))
        brow_x_out = float(np.percentile(np.abs(brow_pos[:, 0]), 92.0))
        brow_z = float(np.median(brow_pos[:, 2]))
    else:
        brow_y = float(eye_y + 0.036)
        brow_x_in, brow_x_out, brow_z = 0.016, 0.058, float(eye_z + 0.008)

    # 4) Reference face-skin KD-tree carrying exact lip-parting tag (+1 upper lip, -1 lower lip/jaw, 0 neutral)
    lip_tag = np.zeros((len(face_pos),), dtype=np.float32)
    lip_tag[up_m] = 1.0
    lip_tag[dn_m] = -1.0
    # Continuous signed jaw weight (how much vertex follows lower jaw in `aa`)
    aa_dn_mag = np.clip(-dp_aa[:, 1] / max(0.004, float(-dp_aa[:, 1].min())), 0.0, 1.0).astype(np.float32)
    aa_up_mag = np.clip(dp_aa[:, 1] / max(0.002, float(dp_aa[:, 1].max())), 0.0, 1.0).astype(np.float32)

    return {
        "eye_l": eye_l,
        "eye_r": eye_r,
        "eye_x": eye_x,
        "eye_y": eye_y,
        "eye_z": eye_z,
        "eye_w": eye_w,
        "eye_h": eye_h,
        "mouth_y": mouth_y,
        "mouth_z": mouth_z,
        "mouth_hw": mouth_hw,
        "chin_y": chin_y,
        "nose_y": nose_y,
        "nose_z": nose_z,
        "brow_y": brow_y,
        "brow_x_in": brow_x_in,
        "brow_x_out": brow_x_out,
        "brow_z": brow_z,
        "face_tree": cKDTree(face_pos),
        "face_lip_tag": lip_tag,
        "face_aa_dn": aa_dn_mag,
        "face_aa_up": aa_up_mag,
    }


def _synthesize_arkit51_for_primitive(
    pos: np.ndarray,
    authored: dict[str, np.ndarray],
    lm: dict[str, Any],
    *,
    role: str,  # "face" | "outline" | "faceparts" | "brow" | "iris_l" | "iris_r"
) -> dict[str, np.ndarray]:
    """Synthesize all 51 canonical ARKit morph deltas `(N, 3)` for a single mesh primitive."""
    N = int(pos.shape[0])
    Z = np.zeros((N, 3), dtype=np.float32)
    out: dict[str, np.ndarray] = {k: Z.copy() for k in ARKIT_51_NAMES}

    # --- Special fast path for LeftIris / RightIris (anime eyeWide pupil shrink!) ---
    if role in ("iris_l", "iris_r"):
        surp = authored.get("surprised", Z)
        if role == "iris_l":
            out["eyeWideLeft"] = (surp * 0.65).astype(np.float32)
        else:
            out["eyeWideRight"] = (surp * 0.65).astype(np.float32)
        return out

    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    wL = _sstep(-0.008, +0.008, x)
    wR = (1.0 - wL).astype(np.float32)

    def get_a(name: str) -> np.ndarray:
        return authored.get(name, Z)

    # --- Special clean path for BrowOverHair (96 verts floating brows over bangs!) ---
    if role == "brow":
        d_ang = get_a("angry")
        d_sad = get_a("sad")
        d_surp = get_a("surprised")
        d_hap = get_a("happy")
        d_rel = get_a("relaxed")

        # Strict left/right separation on floating brows (|x| > 0.005)
        bL = (x > 0.0).astype(np.float32)
        bR = (1.0 - bL).astype(np.float32)
        x_abs = np.abs(x)
        w_in = _sstep(lm["brow_x_out"] * 0.85, lm["brow_x_in"] * 1.15, x_abs)
        w_out = _sstep(lm["brow_x_in"] * 1.10, lm["brow_x_out"] * 0.92, x_abs)

        out["browDownLeft"] = d_ang * bL[:, None]
        out["browDownRight"] = d_ang * bR[:, None]
        # Pure inner brow raise (combine authored sad inner tilt + extra inner upward arch)
        inner_up = d_sad * (0.75 + 0.25 * w_in)[:, None]
        inner_up[:, 1] += 0.0022 * w_in
        out["browInnerUp"] = inner_up.astype(np.float32)
        # Asymmetric outer brow raise (authored surprised + smooth outer arch lift for unmistakable single-brow raise!)
        outer_extra = np.zeros_like(Z)
        outer_extra[:, 1] = 0.0038 * (0.35 + 0.65 * w_out)
        out["browOuterUpLeft"] = ((d_surp + outer_extra) * bL[:, None]).astype(np.float32)
        out["browOuterUpRight"] = ((d_surp + outer_extra) * bR[:, None]).astype(np.float32)
        # Subtle eye-squint / cheek-squint / nose-sneer brow sympathy
        out["eyeSquintLeft"] = (d_rel * 0.35 * bL[:, None]).astype(np.float32)
        out["eyeSquintRight"] = (d_rel * 0.35 * bR[:, None]).astype(np.float32)
        out["cheekSquintLeft"] = (d_hap * 0.45 * bL[:, None]).astype(np.float32)
        out["cheekSquintRight"] = (d_hap * 0.45 * bR[:, None]).astype(np.float32)
        out["noseSneerLeft"] = (d_ang * 0.28 * w_in[:, None] * bL[:, None]).astype(np.float32)
        out["noseSneerRight"] = (d_ang * 0.28 * w_in[:, None] * bR[:, None]).astype(np.float32)
        return out

    # --- Full Face / Outline / FaceParts anatomical masks ---
    eye_y = lm["eye_y"]
    eye_h = lm["eye_h"]
    eye_x = lm["eye_x"]
    eye_z = lm["eye_z"]
    mouth_y = lm["mouth_y"]
    mouth_z = lm["mouth_z"]
    mouth_hw = lm["mouth_hw"]
    chin_y = lm["chin_y"]
    nose_y = lm["nose_y"]

    # Clean disjoint vertical region masks (mouth band vs eye band vs brow band!)
    mid_me = 0.5 * (mouth_y + eye_y)  # ~1.472
    w_mouth_band = _sstep(mid_me + 0.007, mid_me - 0.007, y) * _sstep(mouth_z - 0.075, mouth_z - 0.045, z)
    w_eye_band = _sstep(mid_me - 0.004, mid_me + 0.010, y) * _sstep(eye_y + eye_h * 1.15, eye_y + eye_h * 0.65, y)
    w_upper_face = _sstep(mid_me - 0.004, mid_me + 0.010, y)

    # Use THIS primitive's OWN authored `aa` displacement for 100% topology-exact upper/lower lip separation!
    # (Eliminates nearest-neighbor seam collisions on tightly-zipped anime closed lips between FaceSkin & FaceParts!)
    d_aa = get_a("aa")
    aa_y = d_aa[:, 1]
    max_up_y = max(0.002, float(aa_y.max()))
    max_dn_y = max(0.004, float(-aa_y.min()))
    is_upper_lip = (aa_y > 0.00025).astype(np.float32)
    is_lower_lip = (aa_y < -0.00025).astype(np.float32)
    aa_up = np.clip(aa_y / max_up_y, 0.0, 1.0).astype(np.float32)
    aa_dn = np.clip(-aa_y / max_dn_y, 0.0, 1.0).astype(np.float32)
    d_aa_up = np.where((aa_y > 0.0001)[:, None], d_aa, 0.0).astype(np.float32)
    d_aa_dn = np.where((aa_y < -0.0001)[:, None], d_aa, 0.0).astype(np.float32)

    near_mouth = _gauss3(pos, np.array([0.0, mouth_y, mouth_z], np.float32), (mouth_hw * 1.55, 0.015, 0.025))
    upper_lip_w = is_upper_lip * near_mouth
    lower_lip_w = is_lower_lip * near_mouth
    front_mouth = _sstep(mouth_z - 0.024, mouth_z - 0.006, z)
    upper_rim_w = upper_lip_w * front_mouth
    lower_rim_w = lower_lip_w * front_mouth

    # Authored source deltas
    d_bl = get_a("blinkleft")
    d_br = get_a("blinkright")
    d_ang = get_a("angry")
    d_sad = get_a("sad")
    d_surp = get_a("surprised")
    d_hap = get_a("happy")
    d_smi = get_a("smile")
    d_rel = get_a("relaxed")
    d_oh = get_a("oh")
    d_ou = get_a("ou")
    d_ee = get_a("ee")
    d_ih = get_a("ih")

    # ============================================================
    # 1. EYES & EYELIDS (14 ARKit channels)
    # ============================================================
    out["eyeBlinkLeft"] = d_bl.copy()
    out["eyeBlinkRight"] = d_br.copy()

    # Wide eyes: authored surprised restricted strictly to each eye
    out["eyeWideLeft"] = (d_surp * (w_eye_band * wL)[:, None]).astype(np.float32)
    out["eyeWideRight"] = (d_surp * (w_eye_band * wR)[:, None]).astype(np.float32)

    # Eye squint: lower-lid upward squint + subtle upper-lid narrowing from authored happy/relaxed
    lid_l_act = np.clip(np.linalg.norm(d_bl, axis=1) / 0.003, 0.0, 1.0).astype(np.float32)
    lid_r_act = np.clip(np.linalg.norm(d_br, axis=1) / 0.003, 0.0, 1.0).astype(np.float32)
    low_eye_w = _sstep(eye_y + 0.003, eye_y - 0.010, y) * w_eye_band
    sq_l = d_hap * (w_eye_band * wL)[:, None] * 0.55 + d_bl * 0.22
    sq_r = d_hap * (w_eye_band * wR)[:, None] * 0.55 + d_br * 0.22
    sq_l[:, 1] += 0.0024 * low_eye_w * wL
    sq_r[:, 1] += 0.0024 * low_eye_w * wR
    out["eyeSquintLeft"] = sq_l.astype(np.float32)
    out["eyeSquintRight"] = sq_r.astype(np.float32)

    # Eyelid gaze-follow (smooth natural eyelid tracking as eyes look up/down/in/out!)
    out["eyeLookDownLeft"] = (d_bl * 0.38).astype(np.float32)
    out["eyeLookDownRight"] = (d_br * 0.38).astype(np.float32)
    out["eyeLookUpLeft"] = (out["eyeWideLeft"] * 0.55).astype(np.float32)
    out["eyeLookUpRight"] = (out["eyeWideRight"] * 0.55).astype(np.float32)
    # Subtle horizontal lid shift (1.1 mm) following inward/outward glance
    for nm, lid_m, dx_mm in (
        ("eyeLookInLeft", lid_l_act, -0.0011),
        ("eyeLookOutLeft", lid_l_act, +0.0011),
        ("eyeLookInRight", lid_r_act, +0.0011),
        ("eyeLookOutRight", lid_r_act, -0.0011),
    ):
        arr = np.zeros_like(Z)
        arr[:, 0] = dx_mm * lid_m
        out[nm] = arr

    # ============================================================
    # 2. BROWS (5 ARKit channels on Face + FaceParts upper eye-crease)
    # ============================================================
    # Decouple upper-face part of authored angry/sad/surprised cleanly per side
    out["browDownLeft"] = (d_ang * (w_upper_face * wL)[:, None]).astype(np.float32)
    out["browDownRight"] = (d_ang * (w_upper_face * wR)[:, None]).astype(np.float32)
    w_inner_x = _sstep(eye_x * 1.10, eye_x * 0.55, np.abs(x))
    out["browInnerUp"] = (d_sad * (w_upper_face * (0.45 + 0.55 * w_inner_x))[:, None]).astype(np.float32)
    out["browOuterUpLeft"] = (d_surp * (w_upper_face * wL * (1.0 - 0.45 * w_inner_x))[:, None] * 0.85).astype(np.float32)
    out["browOuterUpRight"] = (d_surp * (w_upper_face * wR * (1.0 - 0.45 * w_inner_x))[:, None] * 0.85).astype(np.float32)

    # ============================================================
    # 3. JAW (4 ARKit channels — Outline stays 100% locked!)
    # ============================================================
    out["jawOpen"] = d_aa.copy()

    # Lower jaw mask: smooth chin/lower-face spatial field (identical across FaceSkin, Outline & FaceParts -> zero lip split!)
    chin_bell = _sstep(mouth_y + 0.010, mouth_y - 0.014, y) * _sstep(mouth_z - 0.075, mouth_z - 0.032, z)
    jaw_full_w = np.maximum(aa_dn * 0.85, chin_bell * 0.78).astype(np.float32) * w_mouth_band

    jf = np.zeros_like(Z)
    jf[:, 2] = 0.0032 * jaw_full_w
    jf[:, 1] = -0.0006 * jaw_full_w
    out["jawForward"] = jf

    jl = np.zeros_like(Z)
    jl[:, 0] = +0.0042 * jaw_full_w
    jl[:, 1] = -0.0005 * jaw_full_w
    out["jawLeft"] = jl
    jr = jl.copy()
    jr[:, 0] = -jr[:, 0]
    out["jawRight"] = jr

    # ============================================================
    # 4. MOUTH & LIPS (23 ARKit channels)
    # ============================================================
    # mouthClose counters lip opening when jawOpen is active
    out["mouthClose"] = (-0.52 * d_aa * np.clip(upper_lip_w + lower_lip_w, 0.0, 1.0)[:, None]).astype(np.float32)
    out["mouthFunnel"] = (d_oh * w_mouth_band[:, None]).astype(np.float32)
    out["mouthPucker"] = (d_ou * w_mouth_band[:, None]).astype(np.float32)

    # Whole mouth shift L/R (both lips + surrounding smile skin move together cleanly)
    mouth_shift_w = _gauss3(pos, np.array([0.0, mouth_y, mouth_z], np.float32), (mouth_hw * 1.95, 0.020, 0.035)) * w_mouth_band
    ml = np.zeros_like(Z)
    ml[:, 0] = +0.0050 * mouth_shift_w
    out["mouthLeft"] = ml
    mr = ml.copy()
    mr[:, 0] = -mr[:, 0]
    out["mouthRight"] = mr

    # Mouth corners for crisp asymmetric smiles, frowns, dimples, stretches!
    cL = np.array([+mouth_hw * 0.92, mouth_y, mouth_z - 0.004], dtype=np.float32)
    cR = np.array([-mouth_hw * 0.92, mouth_y, mouth_z - 0.004], dtype=np.float32)
    w_cL = _gauss3(pos, cL, (mouth_hw * 0.85, 0.013, 0.024)) * w_mouth_band
    w_cR = _gauss3(pos, cR, (mouth_hw * 0.85, 0.013, 0.024)) * w_mouth_band

    # mouthSmileLeft / Right: blend authored smile+happy (mouth only!) + dedicated corner lift for cheeky smirks!
    base_smile_m = (d_smi * 0.70 + d_hap * 0.45) * w_mouth_band[:, None]
    sm_extra_l = np.zeros_like(Z)
    sm_extra_l[:, 0] = +0.0028 * w_cL
    sm_extra_l[:, 1] = +0.0038 * w_cL
    sm_extra_l[:, 2] = -0.0018 * w_cL
    sm_extra_r = sm_extra_l.copy()
    sm_extra_r[:, 0] = -0.0028 * w_cR
    sm_extra_r[:, 1] = +0.0038 * w_cR
    sm_extra_r[:, 2] = -0.0018 * w_cR
    out["mouthSmileLeft"] = (base_smile_m * wL[:, None] + sm_extra_l).astype(np.float32)
    out["mouthSmileRight"] = (base_smile_m * wR[:, None] + sm_extra_r).astype(np.float32)

    # mouthFrownLeft / Right: authored sad (mouth only!) + crisp corner downturn
    base_sad_m = d_sad * w_mouth_band[:, None] * 0.65
    fr_l = np.zeros_like(Z)
    fr_l[:, 1] = -0.0034 * w_cL
    fr_l[:, 2] = -0.0010 * w_cL
    fr_r = np.zeros_like(Z)
    fr_r[:, 1] = -0.0034 * w_cR
    fr_r[:, 2] = -0.0010 * w_cR
    out["mouthFrownLeft"] = (base_sad_m * wL[:, None] + fr_l).astype(np.float32)
    out["mouthFrownRight"] = (base_sad_m * wR[:, None] + fr_r).astype(np.float32)

    # mouthDimpleLeft / Right: authored ih (mouth only!) + corner inward dimple pull
    dm_l = (d_ih * (w_mouth_band * wL)[:, None] * 0.55).astype(np.float32)
    dm_l[:, 0] += +0.0022 * w_cL
    dm_l[:, 2] += -0.0022 * w_cL
    dm_r = (d_ih * (w_mouth_band * wR)[:, None] * 0.55).astype(np.float32)
    dm_r[:, 0] += -0.0022 * w_cR
    dm_r[:, 2] += -0.0022 * w_cR
    out["mouthDimpleLeft"] = dm_l
    out["mouthDimpleRight"] = dm_r

    # mouthStretchLeft / Right: authored ee (mouth only!) + outward-downward pull
    st_l = (d_ee * (w_mouth_band * wL)[:, None] * 0.60).astype(np.float32)
    st_l[:, 0] += +0.0026 * w_cL
    st_l[:, 1] += -0.0020 * w_cL
    st_r = (d_ee * (w_mouth_band * wR)[:, None] * 0.60).astype(np.float32)
    st_r[:, 0] += -0.0026 * w_cR
    st_r[:, 1] += -0.0020 * w_cR
    out["mouthStretchLeft"] = st_l
    out["mouthStretchRight"] = st_r

    # mouthUpperUpLeft / Right: authored upper-lip lift from `aa` (100% smooth anime curve, zero zig-zag!)
    out["mouthUpperUpLeft"] = (d_aa_up * (0.95 * wL)[:, None]).astype(np.float32)
    out["mouthUpperUpRight"] = (d_aa_up * (0.95 * wR)[:, None]).astype(np.float32)

    # mouthLowerDownLeft / Right: authored lower-lip drop from `aa` (reveals clean anime open mouth per side!)
    out["mouthLowerDownLeft"] = (d_aa_dn * (0.52 * wL)[:, None]).astype(np.float32)
    out["mouthLowerDownRight"] = (d_aa_dn * (0.52 * wR)[:, None]).astype(np.float32)

    # mouthRollUpper / Lower: smooth inward lip tuck driven by own authored `aa` partition (zero FaceSkin poke-through!)
    ru = np.zeros_like(Z)
    ru[:, 1] = -0.0014 * upper_rim_w
    ru[:, 2] = -0.0014 * upper_rim_w
    out["mouthRollUpper"] = (ru + d_ou * (0.28 * is_upper_lip)[:, None]).astype(np.float32)

    rl = np.zeros_like(Z)
    rl[:, 1] = +0.0014 * lower_rim_w
    rl[:, 2] = -0.0014 * lower_rim_w
    out["mouthRollLower"] = (rl + d_ou * (0.28 * is_lower_lip)[:, None]).astype(np.float32)

    # mouthPressLeft / Right: smooth uniform horizontal compression + subtle authored `ou` seal (keeps FaceParts unbroken!)
    w_m_smooth = _gauss3(pos, np.array([0.0, mouth_y, mouth_z], np.float32), (mouth_hw * 1.45, 0.013, 0.022)) * w_mouth_band
    pr_l = (d_ou * (0.30 * w_mouth_band * wL)[:, None]).astype(np.float32)
    pr_l[:, 0] -= 0.0014 * w_m_smooth * wL * np.sign(x)
    pr_l[:, 1] += 0.0008 * w_m_smooth * wL
    pr_r = (d_ou * (0.30 * w_mouth_band * wR)[:, None]).astype(np.float32)
    pr_r[:, 0] -= 0.0014 * w_m_smooth * wR * np.sign(x)
    pr_r[:, 1] += 0.0008 * w_m_smooth * wR
    out["mouthPressLeft"] = pr_l
    out["mouthPressRight"] = pr_r

    # mouthShrugUpper / Lower: smooth continuous anime pout / chin lift (identical field across FaceSkin & FaceParts!)
    w_ctr_m = _gauss3(pos, np.array([0.0, mouth_y, mouth_z], np.float32), (mouth_hw * 1.20, 0.014, 0.024)) * w_mouth_band
    su = (d_ou * (0.38 * w_mouth_band)[:, None]).astype(np.float32)
    su[:, 1] += 0.0018 * w_ctr_m
    out["mouthShrugUpper"] = su

    sl = (d_ou * (0.35 * w_mouth_band)[:, None]).astype(np.float32)
    sl[:, 1] += 0.0022 * (w_ctr_m + 0.35 * chin_bell * w_mouth_band)
    out["mouthShrugLower"] = sl

    # ============================================================
    # 5. CHEEKS, NOSE & TONGUE (5 ARKit channels)
    # ============================================================
    # cheekPuff: iconic cute anime puffy-cheek pout! (smoothly exclude eyes & mouth slit!)
    chk_y = mouth_y + 0.36 * (eye_y - mouth_y)
    chk_x = eye_x * 0.92
    chk_z = mouth_z - 0.014
    w_chk_l = _gauss3(pos, np.array([+chk_x, chk_y, chk_z], np.float32), (0.022, 0.018, 0.024))
    w_chk_r = _gauss3(pos, np.array([-chk_x, chk_y, chk_z], np.float32), (0.022, 0.018, 0.024))
    safe_chk = (1.0 - 0.85 * w_eye_band) * (1.0 - 0.65 * np.clip(upper_lip_w + lower_lip_w, 0.0, 1.0))
    cp = np.zeros_like(Z)
    cp[:, 0] = (0.0056 * w_chk_l - 0.0056 * w_chk_r) * safe_chk
    cp[:, 2] = 0.0036 * (w_chk_l + w_chk_r) * safe_chk
    cp[:, 1] = -0.0005 * (w_chk_l + w_chk_r) * safe_chk
    out["cheekPuff"] = cp

    # cheekSquintLeft / Right: lower-eye cheek apple lift during genuine smiles
    cs_y = eye_y - eye_h * 0.62
    w_cs_l = _gauss3(pos, np.array([+eye_x * 0.95, cs_y, eye_z + 0.006], np.float32), (0.022, 0.014, 0.022))
    w_cs_r = _gauss3(pos, np.array([-eye_x * 0.95, cs_y, eye_z + 0.006], np.float32), (0.022, 0.014, 0.022))
    cs_l = (d_hap * (w_eye_band * wL)[:, None] * 0.40).astype(np.float32)
    cs_l[:, 1] += 0.0028 * w_cs_l
    cs_l[:, 2] += 0.0012 * w_cs_l
    cs_r = (d_hap * (w_eye_band * wR)[:, None] * 0.40).astype(np.float32)
    cs_r[:, 1] += 0.0028 * w_cs_r
    cs_r[:, 2] += 0.0012 * w_cs_r
    out["cheekSquintLeft"] = cs_l
    out["cheekSquintRight"] = cs_r

    # noseSneerLeft / Right: smooth alar/inner-cheek lift + gentle upper-lip sympathy (zero seam tear!)
    w_ns_l = _gauss3(pos, np.array([+0.014, nose_y, mouth_z + 0.004], np.float32), (0.014, 0.013, 0.020))
    w_ns_r = _gauss3(pos, np.array([-0.014, nose_y, mouth_z + 0.004], np.float32), (0.014, 0.013, 0.020))
    ns_l = (d_aa_up * (0.35 * wL)[:, None]).astype(np.float32)
    ns_l[:, 1] += 0.0028 * w_ns_l
    ns_l[:, 2] += 0.0006 * w_ns_l
    ns_r = (d_aa_up * (0.35 * wR)[:, None]).astype(np.float32)
    ns_r[:, 1] += 0.0028 * w_ns_r
    ns_r[:, 2] += 0.0006 * w_ns_r
    out["noseSneerLeft"] = ns_l
    out["noseSneerRight"] = ns_r

    # tongueOut: gentle mouth-opening + forward protrusion of inner oral floor vertices
    inner_oral = is_lower_lip * _sstep(mouth_z - 0.006, mouth_z - 0.016, z) * _sstep(mouth_hw * 0.9, mouth_hw * 0.3, np.abs(x))
    tg = (d_aa * 0.28).astype(np.float32)
    tg[:, 2] += 0.0065 * inner_oral
    tg[:, 1] += 0.0012 * inner_oral
    out["tongueOut"] = tg

    return out


def upgrade_vrm_to_arkit51(in_path: Path, out_path: Path) -> dict[str, Any]:
    """Upgrade a single VRM 1.0 model to full 51-ARKit sparse morph targets in place (or to `out_path`)."""
    t0 = time.perf_counter()
    gltf, bin_data = _read_glb(in_path)
    meshes = gltf.get("meshes") or []
    mesh_by_name = {m.get("name", ""): (mi, m) for mi, m in enumerate(meshes)}
    if "Face" not in mesh_by_name:
        raise ValueError(f"No 'Face' mesh found in {in_path.name}")

    face_mi, face_mesh = mesh_by_name["Face"]
    face_p0_pos, face_p0_morphs = _extract_primitive_morphs(gltf, bin_data, face_mesh, face_mesh["primitives"][0])
    l_iris_pos = (
        _read_accessor(gltf, bin_data, mesh_by_name["LeftIris"][1]["primitives"][0]["attributes"]["POSITION"]).astype(np.float32)
        if "LeftIris" in mesh_by_name
        else None
    )
    r_iris_pos = (
        _read_accessor(gltf, bin_data, mesh_by_name["RightIris"][1]["primitives"][0]["attributes"]["POSITION"]).astype(np.float32)
        if "RightIris" in mesh_by_name
        else None
    )
    brow_pos = (
        _read_accessor(gltf, bin_data, mesh_by_name["BrowOverHair"][1]["primitives"][0]["attributes"]["POSITION"]).astype(np.float32)
        if "BrowOverHair" in mesh_by_name
        else None
    )

    lm = _discover_face_landmarks(face_p0_pos, face_p0_morphs, l_iris_pos, r_iris_pos, brow_pos)

    # Identify mesh -> glTF node index mapping for VRMC_vrm.expressions.preset bindings
    mesh_to_node: dict[int, int] = {}
    for ni, nd in enumerate(gltf.get("nodes") or []):
        if "mesh" in nd and nd["mesh"] not in mesh_to_node:
            mesh_to_node[int(nd["mesh"])] = ni

    target_meshes = [
        ("Face", "face_multi"),
        ("FaceParts", "faceparts"),
        ("BrowOverHair", "brow"),
        ("LeftIris", "iris_l"),
        ("RightIris", "iris_r"),
    ]
    active_count = 0
    bound_nodes: dict[str, int] = {}
    max_deltas: dict[str, float] = {k: 0.0 for k in ARKIT_51_NAMES}

    for mname, mrole in target_meshes:
        if mname not in mesh_by_name:
            continue
        mi, mesh = mesh_by_name[mname]
        if mi in mesh_to_node:
            bound_nodes[mname] = mesh_to_node[mi]
        # Extract original primitive positions & authored morphs BEFORE updating targetNames!
        orig_prims = [_extract_primitive_morphs(gltf, bin_data, mesh, prim) for prim in mesh["primitives"]]
        mesh.setdefault("extras", {})["targetNames"] = list(ARKIT_51_NAMES)
        mesh["weights"] = [0.0] * len(ARKIT_51_NAMES)

        for pi, (prim, (pos_p, auth_p)) in enumerate(zip(mesh["primitives"], orig_prims)):
            role = ("face" if pi == 0 else "outline") if mrole == "face_multi" else mrole
            deltas = _synthesize_arkit51_for_primitive(pos_p, auth_p, lm, role=role)
            new_targets = []
            for ak in ARKIT_51_NAMES:
                dp = deltas[ak]
                mm = float(np.linalg.norm(dp, axis=1).max()) * 1000.0
                if mm > max_deltas[ak]:
                    max_deltas[ak] = mm
                acc_i = _append_sparse_vec3_accessor(gltf, bin_data, dp)
                new_targets.append({"POSITION": acc_i})
            prim["targets"] = new_targets
            if "extras" in prim and "targetNames" in prim["extras"]:
                prim["extras"]["targetNames"] = list(ARKIT_51_NAMES)

    active_count = sum(1 for v in max_deltas.values() if v > 0.25)

    # Re-map VRMC_vrm.expressions.preset cleanly into our 51 ARKit target indices for full VRM 1.0 compatibility!
    ak_idx = {nm: i for i, nm in enumerate(ARKIT_51_NAMES)}
    vrm1 = (gltf.get("extensions") or {}).get("VRMC_vrm")
    if isinstance(vrm1, dict):
        presets = (vrm1.setdefault("expressions", {})).setdefault("preset", {})
        face_nodes = [bound_nodes[k] for k in ("Face", "FaceParts") if k in bound_nodes]
        brow_nodes = [bound_nodes["BrowOverHair"]] if "BrowOverHair" in bound_nodes else []
        iris_nodes = [bound_nodes[k] for k in ("LeftIris", "RightIris") if k in bound_nodes]
        preset_map = {
            "aa": [(face_nodes, [("jawOpen", 1.0)])],
            "oh": [(face_nodes, [("mouthFunnel", 1.0)])],
            "ou": [(face_nodes, [("mouthPucker", 1.0)])],
            "ee": [(face_nodes, [("mouthStretchLeft", 1.0), ("mouthStretchRight", 1.0)])],
            "ih": [(face_nodes, [("mouthDimpleLeft", 1.0), ("mouthDimpleRight", 1.0)])],
            "blink": [(face_nodes, [("eyeBlinkLeft", 1.0), ("eyeBlinkRight", 1.0)])],
            "blinkLeft": [(face_nodes, [("eyeBlinkLeft", 1.0)])],
            "blinkRight": [(face_nodes, [("eyeBlinkRight", 1.0)])],
            "happy": [(face_nodes + brow_nodes, [("mouthSmileLeft", 1.0), ("mouthSmileRight", 1.0), ("cheekSquintLeft", 0.7), ("cheekSquintRight", 0.7)])],
            "angry": [(face_nodes + brow_nodes, [("browDownLeft", 1.0), ("browDownRight", 1.0), ("noseSneerLeft", 0.5), ("noseSneerRight", 0.5)])],
            "sad": [(face_nodes + brow_nodes, [("browInnerUp", 1.0), ("mouthFrownLeft", 0.85), ("mouthFrownRight", 0.85)])],
            "relaxed": [(face_nodes + brow_nodes, [("eyeSquintLeft", 0.8), ("eyeSquintRight", 0.8), ("mouthSmileLeft", 0.45), ("mouthSmileRight", 0.45)])],
            "surprised": [(face_nodes + brow_nodes + iris_nodes, [("eyeWideLeft", 1.0), ("eyeWideRight", 1.0), ("browOuterUpLeft", 0.85), ("browOuterUpRight", 0.85), ("jawOpen", 0.45)])],
        }
        for pname, rules in preset_map.items():
            binds = []
            for nlist, chans in rules:
                for ni in nlist:
                    for ch_name, ch_w in chans:
                        binds.append({"node": ni, "index": ak_idx[ch_name], "weight": ch_w})
            presets[pname] = {
                "morphTargetBinds": binds,
                "isBinary": False,
                "overrideBlink": "none",
                "overrideLookAt": "none",
                "overrideMouth": "none",
            }

    _write_glb(out_path, gltf, bin_data)
    return {
        "file": out_path.name,
        "active_51": active_count,
        "min_mm": round(min(max_deltas.values()), 2),
        "max_mm": round(max(max_deltas.values()), 2),
        "size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Upgrade VRM 1.0 avatars to full 51-channel ARKit facial morphs")
    ap.add_argument("--in-file", type=Path, help="Single VRM file to upgrade")
    ap.add_argument("--out-file", type=Path, default=None, help="Optional output path (defaults to in-place)")
    ap.add_argument("--batch-dir", type=Path, help="Upgrade all matching VRM files in a directory")
    ap.add_argument("--glob", type=str, default="*_cpp_*.vrm", help="Glob pattern for --batch-dir")
    args = ap.parse_args()

    if args.in_file:
        dst = args.out_file or args.in_file
        res = upgrade_vrm_to_arkit51(args.in_file, dst)
        print(f"UPGRADED {res['file']:36s} | {res['active_51']}/51 active ({res['min_mm']:.2f}-{res['max_mm']:.1f} mm) | {res['size_mb']:.2f} MB | {res['elapsed_s']:.2f}s")
        return 0

    if args.batch_dir:
        files = sorted(args.batch_dir.glob(args.glob))
        if not files:
            raise SystemExit(f"No files matched {args.glob} in {args.batch_dir}")
        for fp in files:
            res = upgrade_vrm_to_arkit51(fp, fp)
            print(f"UPGRADED {res['file']:36s} | {res['active_51']}/51 active ({res['min_mm']:.2f}-{res['max_mm']:.1f} mm) | {res['size_mb']:.2f} MB | {res['elapsed_s']:.2f}s", flush=True)
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
