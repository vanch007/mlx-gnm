"""Unit & HTTP integration tests for multi-project management and video import APIs."""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from mlx_gnm.mocap.project_manager import StudioProjectManager
from mlx_gnm.mocap.studio_routes import make_handler
from mlx_gnm.mocap.web_studio import DEFAULT_ASSET_PATH, GNMStudioEngine


@pytest.mark.skipif(not DEFAULT_ASSET_PATH.exists(), reason="Default motion_gnm_body.npz not built")
def test_project_manager_and_http_routes(tmp_path: Path) -> None:
    proj_root = tmp_path / "studio_projects"
    pm = StudioProjectManager(DEFAULT_ASSET_PATH, projects_dir=proj_root)

    # 1. Built-in default project is always registered and protected from deletion/rename
    projs = pm.list_projects()
    assert len(projs) == 1
    assert projs[0]["id"] == "default"
    assert projs[0]["builtin"] is True
    assert projs[0]["num_frames"] > 0

    with pytest.raises(ValueError):
        pm.delete_project("default")
    with pytest.raises(ValueError):
        pm.rename_project("default", "hack")
    assert pm.get_project("../etc/passwd") is None

    # 2. Create a mock persisted user project and verify discovery, rename, hot-swap, and delete
    fake_id = "proj_test_001"
    fake_dir = proj_root / fake_id
    fake_dir.mkdir(parents=True)
    copied_npz = fake_dir / "motion_gnm_body.npz"
    shutil.copy2(DEFAULT_ASSET_PATH, copied_npz)
    (fake_dir / "project.json").write_text(
        json.dumps(
            {
                "id": fake_id,
                "name": "测试导入舞",
                "created_at": "2026-12-22T06:00:00+00:00",
                "asset_path": str(copied_npz),
                "source_video": None,
                "num_frames": projs[0]["num_frames"],
                "fps": 30.0,
                "duration_s": 14.9,
                "has_face_fusion": True,
                "has_foot_lock": True,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    assert len(pm.list_projects()) == 2
    renamed = pm.rename_project(fake_id, "街舞精修版")
    assert renamed["name"] == "街舞精修版"

    # 3. Spin up ephemeral HTTP server and test live endpoints + MLX hot-swap
    engine = GNMStudioEngine(DEFAULT_ASSET_PATH, project_id="default", project_name=pm.default_project["name"])
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine, pm))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/api/projects") as r:
            body = json.loads(r.read().decode("utf-8"))
        assert body["active_project_id"] == "default"
        assert len(body["projects"]) == 2

        # Hot-swap to user project (< 200ms)
        req = urllib.request.Request(f"{base}/api/projects/{fake_id}/activate", method="POST", data=b"{}")
        with urllib.request.urlopen(req) as r:
            act = json.loads(r.read().decode("utf-8"))
        assert act["active"]["project_id"] == fake_id
        assert engine.active_project_id == fake_id

        # Empty upload returns 400
        req_empty = urllib.request.Request(
            f"{base}/api/projects/import?filename=empty.mp4",
            method="POST",
            data=b"",
            headers={"Content-Type": "video/mp4"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_empty)
        assert exc_info.value.code == 400

        # Deleting currently active project auto-switches safely back to "default"
        req_del = urllib.request.Request(f"{base}/api/projects/{fake_id}", method="DELETE")
        with urllib.request.urlopen(req_del) as r:
            del_res = json.loads(r.read().decode("utf-8"))
        assert del_res["deleted"] == fake_id
        assert del_res["switched_to"]["project_id"] == "default"
        assert engine.active_project_id == "default"
        assert not fake_dir.exists()
    finally:
        server.shutdown()
        server.server_close()


def test_so3_smoothing_and_procrustes_camera_decoupling() -> None:
    import numpy as np
    from scipy.spatial.transform import Rotation
    from mlx_gnm.mocap.camera_motion import _level_vector_to_y_up, _procrustes_rotation_ransac
    from mlx_gnm.mocap.retarget import smooth_rotations_so3

    # 1. Verify SO(3) smoothing never collapses across ±pi 180-deg spin boundary!
    angles = np.linspace(2.7, 3.6, 20)  # crosses pi = 3.14159!
    wrapped = np.zeros((20, 1, 3), dtype=np.float32)
    for t, a in enumerate(angles):
        a_w = ((a + np.pi) % (2.0 * np.pi)) - np.pi
        wrapped[t, 0, 1] = a_w
    sm = smooth_rotations_so3(wrapped, freq=30.0)
    # Every smoothed frame must remain close to ~pi (~180 deg), NOT averaged through 0!
    sm_ang = np.linalg.norm(sm[:, 0, :], axis=-1)
    assert float(sm_ang.min()) > 2.6, f"SO(3) filter collapsed across pi: min={sm_ang.min()}"

    # 2. Verify RANSAC Procrustes recovers exact camera rotation with 20% outliers
    rng = np.random.default_rng(42)
    u0 = rng.normal(size=(100, 3))
    u0[:, 2] = -np.abs(u0[:, 2]) - 1.0
    u0 /= np.linalg.norm(u0, axis=-1, keepdims=True)
    R_true = Rotation.from_euler("YXZ", [0.12, -0.05, 0.02]).as_matrix()
    u1 = u0 @ R_true.T
    # Inject 20% gross outliers
    u1[:20] = rng.normal(size=(20, 3))
    u1[:20] /= np.linalg.norm(u1[:20], axis=-1, keepdims=True)
    R_est, inl = _procrustes_rotation_ransac(u0, u1)
    err_deg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_est.T @ R_true).as_rotvec())))
    assert inl >= 0.78 and err_deg < 0.2, f"RANSAC Procrustes error {err_deg:.3f} deg (inl={inl})"

    # 3. Verify gravity leveling maps tilted up-vector strictly to [0, 1, 0]
    tilted = np.array([0.1, 0.96, -0.25], dtype=np.float64)
    R_lvl = _level_vector_to_y_up(tilted)
    leveled = R_lvl @ (tilted / np.linalg.norm(tilted))
    assert np.allclose(leveled, [0.0, 1.0, 0.0], atol=1e-5)


def test_soft_tissue_68_joints_and_pelvic_arch() -> None:
    import numpy as np
    from mlx_gnm.mocap.soft_tissue import (
        SECONDARY_BIND_CENTERS,
        SECONDARY_JOINT_NAMES,
        apply_pelvis_arch_and_chest_pop,
        build_soft_tissue_weights,
        solve_soft_tissue_dynamics,
    )
    from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame

    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    W = build_soft_tissue_weights(body)
    assert W.shape == (4, body.num_vertices)
    assert len(SECONDARY_JOINT_NAMES) == 4

    # 1. Strict zero-bleed on head AND front belly (glutes must never bulge the stomach!)
    v0 = np.asarray(body.template_vertex_positions, dtype=np.float32)
    head = body.vertex_group_mask("head")
    front_belly = (v0[:, 2] > 0.04) & (v0[:, 1] > 0.78) & (v0[:, 1] < 1.04)
    assert float(W[:, head].max()) == 0.0, "Soft-tissue weights leaked onto head"
    assert float(W[2:, front_belly].max()) == 0.0, "Glute weights leaked onto front belly"
    assert all(float(W[k].max()) > 0.99 for k in range(4)), "All 4 secondary lobes must peak at 1.0"

    # 2. Static pose produces exact 0.0 mm displacement; bouncing torso produces bounded realistic physics
    T = 60
    tfs = np.repeat(np.eye(4, dtype=np.float32)[None, None, :, :], T, axis=0)
    tfs = np.repeat(tfs, body.num_joints, axis=1)
    j_bind = np.asarray(body.template_joint_positions, dtype=np.float32)
    tfs[:, :, :3, 3] = j_bind[None, :, :]

    u_stat, sec_stat = solve_soft_tissue_dynamics(tfs, j_bind, fps=30.0, chest_bounce=1.2, glute_bounce=1.2)
    assert float(np.max(np.abs(u_stat))) < 1e-6
    assert np.allclose(sec_stat[0], SECONDARY_BIND_CENTERS, atol=1e-4)

    # Inject 3.5 Hz dance bounce (+4 cm vertical oscillation on hips & spine_3)
    t_arr = np.arange(T, dtype=np.float32) / 30.0
    tfs_dyn = tfs.copy()
    tfs_dyn[:, :, 1, 3] += 0.04 * np.sin(2.0 * np.pi * 3.5 * t_arr)[:, None]
    u_dyn, _ = solve_soft_tissue_dynamics(tfs_dyn, j_bind, fps=30.0, chest_bounce=1.2, glute_bounce=1.2)
    peak_chest_mm = float(np.linalg.norm(u_dyn[:, :2, :], axis=-1).max() * 1000.0)
    peak_glute_mm = float(np.linalg.norm(u_dyn[:, 2:, :], axis=-1).max() * 1000.0)
    assert 3.0 < peak_chest_mm <= 26.5, f"Unexpected chest bounce peak: {peak_chest_mm:.2f} mm"
    assert 2.0 < peak_glute_mm <= 22.5, f"Unexpected glute bounce peak: {peak_glute_mm:.2f} mm"

    # 3. Pelvic anterior tilt tilts hips +X while counter-arching spine & flexing legs so feet stay planted
    rots = np.zeros((T, body.num_joints, 3), dtype=np.float32)
    arched = apply_pelvis_arch_and_chest_pop(rots, pelvis_arch=1.0, chest_pop=0.0, fps=30.0)
    assert float(arched[0, 0, 0]) > 0.14  # hips anterior tilt +X
    assert float(arched[0, 1, 0]) < -0.08  # spine_1 lumbar counter-arch
    assert float(arched[0, 56, 0]) < -0.12  # left_leg counter-flex to keep legs vertical
    assert float(arched[0, 60, 0]) < -0.12  # right_leg counter-flex
    # Sum of hips + spine_1 + spine_2 stays near 0 (upper chest stays upright!)
    assert abs(float(arched[0, 0, 0] + arched[0, 1, 0] + arched[0, 2, 0])) < 1e-3


def test_vision_torso_targets_deroll_and_scale() -> None:
    import numpy as np
    from mlx_gnm.mocap.torso_refiner import _build_vision_torso_targets
    from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame

    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    j_bind = np.asarray(body.template_joint_positions, dtype=np.float32)
    T = 20
    j_init = np.repeat(j_bind[None, :, :], T, axis=0)

    # Synthetic 20-frame hip sway (+/- 60 px on a 350 px torso, hip tilted +/- 18 deg)
    vis_frames = []
    for t in range(T):
        s = float(np.sin(2.0 * np.pi * t / T))
        dx_hip = 60.0 * s / 576.0
        dy_tilt = 22.0 * s / 1024.0  # left hip higher (+s -> smaller y_img!)
        vis_frames.append({
            "f": t,
            "pose": {
                "neck": [0.50, 0.30, 0.7],
                "l_sh": [0.62, 0.32, 0.7],
                "r_sh": [0.38, 0.32, 0.7],
                "root": [0.50 + dx_hip, 0.64, 0.4],
                "l_hip": [0.58 + dx_hip, 0.64 - dy_tilt, 0.4],
                "r_hip": [0.42 + dx_hip, 0.64 + dy_tilt, 0.4],
            },
            "rows": [],
        })
    tgts = _build_vision_torso_targets(vis_frames, j_init, j_bind, 576.0, 1024.0, 30.0, np.zeros(T))
    assert float((tgts["w_pose"] > 0.5).mean()) == 1.0
    # Positive +s -> positive sway_x_m AND positive hip_sin_y (left hip higher!)
    assert float(tgts["sway_x_m"][T // 4]) > 0.05
    assert float(tgts["sway_x_m"][3 * T // 4]) < -0.05
    assert float(tgts["hip_sin_y"][T // 4]) > 0.25
    assert float(tgts["hip_sin_y"][3 * T // 4]) < -0.25


@pytest.mark.skipif(not DEFAULT_ASSET_PATH.exists(), reason="Default motion_gnm_body.npz not built")
def test_source_camera_track_persistence_and_binary_stream(tmp_path: Path) -> None:
    import struct
    import numpy as np
    from mlx_gnm.mocap.editor import GNMBodyMotionAsset
    from mlx_gnm.mocap.source_camera import extract_source_camera_track
    from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame

    # 1. Verify backward-compatible save/load round-trip for `source_camera_poses`
    asset = GNMBodyMotionAsset.load(DEFAULT_ASSET_PATH)
    T = asset.num_frames
    fake_poses = np.zeros((T, 9), dtype=np.float32)
    fake_poses[:, 2] = 2.60   # cam pos z
    fake_poses[:, 5] = 1.10   # cam look_at z
    fake_poses[:, 7] = 1.00   # cam up y
    asset_rt = asset.copy()
    asset_rt.source_camera_poses = fake_poses
    rt_path = tmp_path / "rt_cam.npz"
    asset_rt.save(rt_path)
    loaded = GNMBodyMotionAsset.load(rt_path)
    assert loaded.source_camera_poses is not None
    assert loaded.source_camera_poses.shape == (T, 9)
    assert np.allclose(loaded.source_camera_poses, fake_poses, atol=1e-6)

    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    trk = extract_source_camera_track(loaded, rt_path, body)
    assert trk["method"] == "exact_saved_camera_motion"
    assert 12.0 <= trk["fov_y_deg"] <= 95.0
    assert 0.3 <= trk["aspect"] <= 3.0
    assert np.allclose(trk["pos"][:, 2], 2.60, atol=1e-5)

    # 2. Verify `/api/sequence` binary framing packs 4-byte-aligned `cam_poses_f32` cleanly
    engine = GNMStudioEngine(DEFAULT_ASSET_PATH, project_id="default", project_name="test")
    topo_bytes = engine.topology_binary()
    t_hlen = struct.unpack_from("<I", topo_bytes, 0)[0]
    topo_hdr = json.loads(topo_bytes[4 : 4 + t_hlen].decode("utf-8"))
    assert "source_cam_fov_y" in topo_hdr and "source_cam_aspect" in topo_hdr

    seq_bytes = engine.eval_sequence_binary({"stride": 4, "foot_lock": True, "lock_root_xz": False})
    s_hlen = struct.unpack_from("<I", seq_bytes, 0)[0]
    seq_hdr = json.loads(seq_bytes[4 : 4 + s_hlen].decode("utf-8"))
    assert seq_hdr["has_source_cam"] is True
    body_off = 4 + s_hlen
    cam_off = seq_hdr["source_cam_byte_offset"]
    assert (body_off + cam_off) % 4 == 0, "source_cam_byte_offset must be 4-byte aligned for Float32Array"
    cam_arr = np.frombuffer(seq_bytes, dtype=np.float32, count=seq_hdr["num_frames"] * 9, offset=body_off + cam_off)
    cam_arr = cam_arr.reshape(seq_hdr["num_frames"], 9)
    assert np.isfinite(cam_arr).all()
    # Up vectors should be unit-length and camera should look away from its own position
    fwd_norm = np.linalg.norm(cam_arr[:, 3:6] - cam_arr[:, 0:3], axis=-1)
    up_norm = np.linalg.norm(cam_arr[:, 6:9], axis=-1)
    assert float(fwd_norm.min()) > 1.0
    assert np.allclose(up_norm, 1.0, atol=1e-3)


@pytest.mark.skipif(not DEFAULT_ASSET_PATH.exists(), reason="Default motion_gnm_body.npz not built")
def test_avatar_library_switching_and_routes() -> None:
    import struct
    import numpy as np
    from mlx_gnm.mocap.avatar_library import AvatarLibrary, DEFAULT_AVATARS_DIR

    av_lib = AvatarLibrary(DEFAULT_AVATARS_DIR)
    if not (DEFAULT_AVATARS_DIR / "elon_musk" / "identity.npz").exists():
        pytest.skip("Default avatars not built yet")

    avatars = av_lib.list_avatars()
    ids = [a["id"] for a in avatars]
    assert "source" in ids and "elon_musk" in ids
    assert any(a["id"] == "preset_athletic_male" for a in avatars)

    with pytest.raises(ValueError):
        av_lib.delete_avatar("elon_musk")

    engine = GNMStudioEngine(DEFAULT_ASSET_PATH, project_id="default", project_name="test")
    seq_src = engine.eval_sequence_binary({"stride": 8, "avatar_id": "source"})
    seq_musk = engine.eval_sequence_binary({"stride": 8, "avatar_id": "elon_musk"})
    h_src = json.loads(seq_src[4 : 4 + struct.unpack_from("<I", seq_src, 0)[0]].decode("utf-8"))
    h_musk = json.loads(seq_musk[4 : 4 + struct.unpack_from("<I", seq_musk, 0)[0]].decode("utf-8"))
    assert h_musk["avatar_id"] == "elon_musk"
    assert 180.0 <= h_musk["height_cm"] <= 198.0, f"Unexpected Musk height: {h_musk['height_cm']}"
    assert h_musk["height_cm"] > h_src["height_cm"] + 15.0

    # Verify HTTP routes `/api/avatars` and protected DELETE 400
    with tempfile.TemporaryDirectory() as td:
        pm = StudioProjectManager(DEFAULT_ASSET_PATH, projects_dir=Path(td))
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine, pm, av_lib))
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(f"{base}/api/avatars") as r:
                body = json.loads(r.read().decode("utf-8"))
            assert any(a["id"] == "elon_musk" for a in body["avatars"])
            req_del = urllib.request.Request(f"{base}/api/avatars/elon_musk", method="DELETE")
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req_del)
            assert exc_info.value.code == 400
        finally:
            server.shutdown()
            server.server_close()
