"""HTTP routes for the interactive Pure-MLX GNM Body 3D Studio server."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, unquote, urlparse

from mlx_gnm.mocap.avatar_library import ALLOWED_IMAGE_EXTS, AvatarLibrary
from mlx_gnm.mocap.external_avatars import MAX_GLB_UPLOAD_BYTES
from mlx_gnm.mocap.humanoit_bridge import HUMANOIT_EXPORTS_DIR
from mlx_gnm.mocap.project_manager import MAX_UPLOAD_BYTES, StudioProjectManager

if TYPE_CHECKING:
    from mlx_gnm.mocap.web_studio import GNMStudioEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"
UI_HTML_PATH = Path(__file__).resolve().parent / "studio_ui.html"
_FASTSEEK_CACHE_DIR = Path(__file__).resolve().parents[2] / "outputs" / "studio_projects" / "_fastseek_cache"
_FASTSEEK_LOCK = threading.Lock()
_FASTSEEK_MAP: dict[str, Path] = {}


def _ensure_fast_seek_video(src_path: Path) -> Path:
    """Return a cached zero-B-frame, 5-frame-GOP H.264 MP4 proxy for instant (<6 ms) frame-exact scrubbing.

    Original `source.mp4` is never modified. If `ffmpeg` is absent or transcode fails, falls back safely to `src_path`.
    """
    try:
        st = src_path.stat()
    except OSError:
        return src_path
    cache_key = f"{src_path.resolve()}:{st.st_size}:{int(st.st_mtime)}"
    cached = _FASTSEEK_MAP.get(cache_key)
    if cached and cached.exists():
        return cached
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return src_path
    with _FASTSEEK_LOCK:
        cached = _FASTSEEK_MAP.get(cache_key)
        if cached and cached.exists():
            return cached
        _FASTSEEK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha1(cache_key.encode("utf-8")).hexdigest()[:16]
        dst = _FASTSEEK_CACHE_DIR / f"{digest}_g5_nob.mp4"
        if dst.exists() and dst.stat().st_size > 1024:
            _FASTSEEK_MAP[cache_key] = dst
            return dst
        tmp = _FASTSEEK_CACHE_DIR / f".{digest}_tmp.mp4"
        # Try Apple Silicon hardware VideoToolbox first (~0.35s for 10s HD!), fallback to libx264 ultrafast
        cmds = [
            [
                ffmpeg, "-y", "-loglevel", "error", "-i", str(src_path),
                "-c:v", "h264_videotoolbox", "-b:v", "4500k", "-g", "5", "-bf", "0",
                "-allow_sw", "1", "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(tmp),
            ],
            [
                ffmpeg, "-y", "-loglevel", "error", "-i", str(src_path),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-g", "5", "-bf", "0",
                "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(tmp),
            ],
        ]
        for cmd in cmds:
            try:
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45, check=False)
                if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 1024:
                    tmp.replace(dst)
                    _FASTSEEK_MAP[cache_key] = dst
                    return dst
            except Exception:
                continue
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return src_path


def _qbool(qs: dict[str, list[str]], key: str, default: bool = True) -> bool:
    raw = (qs.get(key) or [None])[0]
    if raw is None:
        return default
    return str(raw).strip().lower() not in ("0", "false", "no", "off")


def _qfloat(qs: dict[str, list[str]], key: str, default: float = 0.0) -> float:
    raw = (qs.get(key) or [None])[0]
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except Exception:
        return default


def _is_port_open(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def make_handler(engine: GNMStudioEngine, projects: StudioProjectManager, avatars: AvatarLibrary | None = None):
    avatar_lib = avatars if avatars is not None else getattr(engine, "avatar_lib", None)
    ext_avatars = getattr(engine, "external_avatars", None)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # keep server output crisp

        def _send_bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, obj: Any, status: int = 200) -> None:
            self._send_bytes(
                json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
                status=status,
            )

        def _serve_audio_with_range(self, path: Path) -> None:
            size = path.stat().st_size
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                spec = rng.replace("bytes=", "").split(",")[0].strip()
                s_str, e_str = spec.split("-", 1)
                start = int(s_str) if s_str else 0
                end = int(e_str) if e_str else size - 1
                end = min(end, size - 1)
                length = max(0, end - start + 1)
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with path.open("rb") as fh:
                    fh.seek(start)
                    self.wfile.write(fh.read(length))
            else:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(size))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with path.open("rb") as fh:
                    self.wfile.write(fh.read())

        def do_GET(self) -> None:
            up = urlparse(self.path)
            parsed = up.path
            if parsed in ("/", "/index.html"):
                self._send_bytes(UI_HTML_PATH.read_bytes(), "text/html; charset=utf-8")
            elif parsed.startswith("/static/"):
                name = Path(parsed).name
                fp = STATIC_DIR / name
                if not fp.exists():
                    self.send_error(404)
                    return
                ctype = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
                self._send_bytes(fp.read_bytes(), ctype)
            elif parsed == "/api/topology":
                self._send_bytes(engine.topology_binary(), "application/octet-stream")
            elif parsed == "/api/audio":
                qs = parse_qs(up.query)
                pid = (qs.get("p") or [None])[0]
                vid_path = engine.audio_path
                if pid:
                    proj = projects.get_project(pid)
                    if proj and proj.get("source_video") and Path(proj["source_video"]).exists():
                        vid_path = Path(proj["source_video"])
                if vid_path and vid_path.exists():
                    self._serve_audio_with_range(_ensure_fast_seek_video(vid_path))
                else:
                    self.send_error(404)
            elif parsed == "/api/projects":
                self._send_json({
                    "active_project_id": engine.active_project_id,
                    "active_project_name": engine.active_project_name,
                    "projects": projects.list_projects(),
                    "jobs": projects.list_jobs(),
                })
            elif parsed == "/api/avatars":
                merged: list[dict[str, Any]] = []
                if ext_avatars is not None:
                    merged.extend(ext_avatars.list_external_avatars())
                if avatar_lib is not None:
                    for item in avatar_lib.list_avatars(projects):
                        merged.append({**item, "render_mode": "gnm"})
                self._send_json({
                    "avatars": merged,
                    "humanoit_drop_dir": str(ext_avatars.humanoit_drop_dir) if ext_avatars else "",
                    "humanoit_exports_dir": str(HUMANOIT_EXPORTS_DIR),
                    "humanoit_server_url": "http://localhost:5848",
                    "humanoit_online": _is_port_open("127.0.0.1", 5848),
                })
            elif parsed.startswith("/api/avatars/external/") and parsed.endswith("/model"):
                parts = parsed.strip("/").split("/")
                if len(parts) == 5 and ext_avatars is not None:
                    mp = ext_avatars.get_model_path(parts[3])
                    if mp and mp.is_file():
                        self._send_bytes(mp.read_bytes(), "model/gltf-binary")
                        return
                self.send_error(404)
            elif parsed.startswith("/api/avatars/external/") and parsed.endswith("/thumb"):
                parts = parsed.strip("/").split("/")
                if len(parts) == 5 and ext_avatars is not None:
                    tp = ext_avatars.get_thumb_path(parts[3])
                    if tp and tp.is_file():
                        ctype = mimetypes.guess_type(str(tp))[0] or "image/jpeg"
                        self._send_bytes(tp.read_bytes(), ctype)
                        return
                self.send_error(404)
            elif parsed.startswith("/api/avatars/") and parsed.endswith("/thumb"):
                parts = parsed.strip("/").split("/")
                if len(parts) == 4 and avatar_lib:
                    tp = avatar_lib.get_thumb_path(parts[2])
                    if tp and tp.exists():
                        ctype = mimetypes.guess_type(str(tp))[0] or "image/jpeg"
                        self._send_bytes(tp.read_bytes(), ctype)
                        return
                self.send_error(404)
            elif parsed.startswith("/api/projects/") and parsed.endswith("/thumb"):
                parts = parsed.strip("/").split("/")
                if len(parts) == 4:
                    tp = projects.get_thumb_path(parts[2])
                    if tp and tp.exists():
                        ctype = mimetypes.guess_type(str(tp))[0] or "image/jpeg"
                        self._send_bytes(tp.read_bytes(), ctype)
                        return
                self.send_error(404)
            elif parsed.startswith("/api/jobs/"):
                job_id = parsed.strip("/").split("/")[-1]
                job = projects.get_job(job_id)
                if job:
                    self._send_json(job)
                else:
                    self._send_json({"error": f"Unknown job: {job_id}"}, status=404)
            elif parsed == "/api/health":
                self._send_json({
                    "status": "ok",
                    "active_project_id": engine.active_project_id,
                    "frames": engine.num_frames,
                    "fps": engine.fps,
                })
            else:
                self.send_error(404)

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path).path
            if parsed.startswith("/api/avatars/"):
                parts = parsed.strip("/").split("/")
                if len(parts) == 3:
                    aid = parts[2]
                    try:
                        if ext_avatars is not None and ext_avatars.has_avatar(aid):
                            ext_avatars.delete_avatar(aid)
                            self._send_json({"deleted": aid})
                            return
                        if avatar_lib is not None:
                            avatar_lib.delete_avatar(aid)
                            self._send_json({"deleted": aid})
                            return
                    except FileNotFoundError as exc:
                        self._send_json({"error": str(exc)}, status=404)
                    except ValueError as exc:
                        self._send_json({"error": str(exc)}, status=400)
                    except Exception as exc:
                        traceback.print_exc()
                        self._send_json({"error": str(exc)}, status=500)
                    return
            if parsed.startswith("/api/projects/"):
                parts = parsed.strip("/").split("/")
                if len(parts) == 3:
                    pid = parts[2]
                    try:
                        projects.delete_project(pid)
                        switched = None
                        if engine.active_project_id == pid:
                            dp = projects.default_project
                            switched = engine.load_project(
                                Path(dp["asset_path"]),
                                Path(dp["source_video"]) if dp.get("source_video") else None,
                                dp["id"],
                                dp["name"],
                            )
                        self._send_json({"deleted": pid, "switched_to": switched})
                    except FileNotFoundError as exc:
                        self._send_json({"error": str(exc)}, status=404)
                    except ValueError as exc:
                        self._send_json({"error": str(exc)}, status=400)
                    except Exception as exc:
                        traceback.print_exc()
                        self._send_json({"error": str(exc)}, status=500)
                    return
            self.send_error(404)

        def do_POST(self) -> None:
            up = urlparse(self.path)
            parsed = up.path
            length = int(self.headers.get("Content-Length", "0"))
            ctype = (self.headers.get("Content-Type") or "").lower()

            if parsed == "/api/projects/import":
                self._handle_import(up.query, length, ctype)
                return

            if parsed == "/api/avatars/from_photo":
                self._handle_avatar_from_photo(up.query, length, ctype)
                return

            if parsed == "/api/avatars/upload_glb":
                self._handle_avatar_upload_glb(up.query, length)
                return

            if parsed == "/api/avatars/import_url":
                self._handle_avatar_import_url(length)
                return

            if parsed.startswith("/api/jobs/") and parsed.endswith("/cancel"):
                parts = parsed.strip("/").split("/")
                if len(parts) == 4:
                    try:
                        self._send_json({"job": projects.cancel_job(parts[2])})
                    except FileNotFoundError as exc:
                        self._send_json({"error": str(exc)}, status=404)
                    return

            if parsed.startswith("/api/projects/") and parsed.endswith("/activate"):
                parts = parsed.strip("/").split("/")
                if len(parts) == 4:
                    pid = parts[2]
                    proj = projects.get_project(pid)
                    if not proj:
                        self._send_json({"error": f"未找到项目: {pid}"}, status=404)
                        return
                    try:
                        info = engine.load_project(
                            Path(proj["asset_path"]),
                            Path(proj["source_video"]) if proj.get("source_video") else None,
                            proj["id"],
                            proj["name"],
                        )
                        self._send_json({"active": info, "project": proj})
                    except Exception as exc:
                        traceback.print_exc()
                        self._send_json({"error": str(exc)}, status=500)
                    return

            raw = self.rfile.read(length) if length > 0 else b""

            if parsed.startswith("/api/projects/") and parsed.endswith("/rename"):
                parts = parsed.strip("/").split("/")
                if len(parts) == 4:
                    try:
                        body = json.loads((raw or b"{}").decode("utf-8"))
                        meta = projects.rename_project(parts[2], str(body.get("name", "")))
                        if engine.active_project_id == parts[2]:
                            engine.active_project_name = meta["name"]
                        self._send_json({"project": meta})
                    except (ValueError, FileNotFoundError) as exc:
                        self._send_json({"error": str(exc)}, status=400)
                    return

            if parsed == "/api/transcode_mp4":
                self._handle_transcode_mp4(raw)
                return

            try:
                spec = json.loads((raw or b"{}").decode("utf-8"))
            except Exception:
                self.send_error(400, "Invalid JSON")
                return
            try:
                if parsed == "/api/sequence":
                    self._send_bytes(engine.eval_sequence_binary(spec), "application/octet-stream")
                elif parsed == "/api/motion_rig":
                    self._send_bytes(engine.eval_motion_rig_binary(spec), "application/octet-stream")
                elif parsed == "/api/frame":
                    self._send_bytes(engine.eval_single_frame_binary(spec), "application/octet-stream")
                elif parsed == "/api/gs/render":
                    jpg_bytes, gs_meta = engine.render_gs_frame_jpeg(spec)
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpg_bytes)))
                    self.send_header("X-GS-GPU-Ms", str(gs_meta.get("gpu_ms", 0)))
                    self.send_header("X-GS-Total-Ms", str(gs_meta.get("total_ms", 0)))
                    self.send_header("X-GS-Splats", str(gs_meta.get("splats", 0)))
                    self.send_header("X-GS-SH-Degree", str(gs_meta.get("sh_degree", 0)))
                    self.send_header("X-GS-Face-Rig", "1" if gs_meta.get("has_face_rig") else "0")
                    self.send_header("X-GS-Height-Cm", str(gs_meta.get("height_cm", 183.0)))
                    self.send_header("X-GS-Head-Pos", json.dumps(gs_meta.get("head_pos", [0.0, 1.58, 0.0])))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(jpg_bytes)
                elif parsed == "/api/export":
                    data, fname, mime, local_dir = engine.export_edited_asset_bytes(spec)
                    self.send_response(200)
                    self.send_header("Content-Type", mime)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                    if local_dir:
                        self.send_header("X-Humanoit-Local-Dir", local_dir)
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_error(404)
            except Exception as exc:
                traceback.print_exc()
                self._send_json({"error": str(exc)}, status=500)

        def _handle_import(self, query_str: str, length: int, ctype: str) -> None:
            try:
                qs = parse_qs(query_str)
                if "application/json" in ctype:
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    body = json.loads(raw.decode("utf-8"))
                    vpath = Path(str(body.get("video_path", "")).strip())
                    job = projects.submit_import_job(
                        raw_video=vpath,
                        name=body.get("name"),
                        source_filename=body.get("filename") or vpath.name,
                        fps=float(body.get("fps", 30.0)),
                        start_sec=float(body.get("start_sec", 0.0)),
                        max_seconds=float(body.get("max_seconds", 0.0)),
                        fuse_face=bool(body.get("fuse_face", True)),
                        foot_lock=bool(body.get("foot_lock", True)),
                        hand_refine=bool(body.get("hand_refine", False)),
                        quality=str(body.get("quality", "standard")),
                    )
                else:
                    if length <= 0:
                        self._send_json({"error": "空上传：请选择一个视频文件。"}, status=400)
                        return
                    if length > MAX_UPLOAD_BYTES:
                        self._send_json(
                            {"error": f"视频超过大小上限 ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB)。"},
                            status=413,
                        )
                        return
                    fname = unquote((qs.get("filename") or [self.headers.get("X-Filename") or "upload.mp4"])[0])
                    pname = unquote((qs.get("name") or [""])[0])
                    pid, pdir, dst = projects.prepare_upload_target(fname)
                    rem = length
                    try:
                        with dst.open("wb") as fh:
                            while rem > 0:
                                chunk = self.rfile.read(min(1024 * 1024, rem))
                                if not chunk:
                                    break
                                fh.write(chunk)
                                rem -= len(chunk)
                    except Exception:
                        shutil.rmtree(pdir, ignore_errors=True)
                        raise
                    job = projects.submit_import_job(
                        raw_video=dst,
                        project_id=pid,
                        project_dir=pdir,
                        name=pname or Path(fname).stem,
                        source_filename=fname,
                        fps=_qfloat(qs, "fps", 30.0),
                        start_sec=_qfloat(qs, "start_sec", 0.0),
                        max_seconds=_qfloat(qs, "max_seconds", 0.0),
                        fuse_face=_qbool(qs, "fuse_face", True),
                        foot_lock=_qbool(qs, "foot_lock", True),
                        hand_refine=_qbool(qs, "hand_refine", False),
                        quality=(qs.get("quality") or ["standard"])[0],
                    )
                self._send_json({"job": job}, status=202)
            except (ValueError, FileNotFoundError) as exc:
                self._send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                traceback.print_exc()
                self._send_json({"error": str(exc)}, status=500)

        def _handle_avatar_from_photo(self, query_str: str, length: int, ctype: str) -> None:
            if avatar_lib is None:
                self._send_json({"error": "角色库未初始化"}, status=500)
                return
            try:
                qs = parse_qs(query_str)
                with tempfile.TemporaryDirectory(prefix="gnm_av_up_") as td:
                    if "application/json" in ctype:
                        raw = self.rfile.read(length) if length > 0 else b"{}"
                        body = json.loads(raw.decode("utf-8"))
                        photo_path = Path(str(body.get("photo_path", "")).strip()).expanduser()
                        name = str(body.get("name") or photo_path.stem or "自定义角色")
                        gender = str(body.get("gender") or "auto").lower()
                        fit_body = bool(body.get("fit_body", True))
                    else:
                        if length <= 0:
                            self._send_json({"error": "空上传：请选择一张人物照片。"}, status=400)
                            return
                        if length > 50 * 1024 * 1024:
                            self._send_json({"error": "图片超过 50 MB 上限。"}, status=413)
                            return
                        fname = unquote((qs.get("filename") or ["avatar.jpg"])[0])
                        ext = Path(fname).suffix.lower()
                        if ext not in ALLOWED_IMAGE_EXTS:
                            ext = ".jpg"
                        photo_path = Path(td) / f"upload{ext}"
                        photo_path.write_bytes(self.rfile.read(length))
                        name = unquote((qs.get("name") or [Path(fname).stem or "自定义角色"])[0])
                        gender = (qs.get("gender") or ["auto"])[0].lower()
                        fit_body = _qbool(qs, "fit_body", True)
                    if not photo_path.exists():
                        self._send_json({"error": f"找不到照片文件: {photo_path}"}, status=400)
                        return
                    if gender not in ("auto", "male", "female"):
                        gender = "auto"
                    cmd = [
                        sys.executable, "-m", "mlx_gnm.mocap.avatar_library",
                        "--avatars-dir", str(avatar_lib.avatars_dir),
                        "--from-photo", str(photo_path),
                        "--name", name,
                        "--gender", gender,
                    ]
                    if not fit_body:
                        cmd.append("--no-fit-body")
                    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                    if res.returncode != 0:
                        tail = (res.stderr or res.stdout)[-400:]
                        raise RuntimeError(f"角色生成失败: {tail}")
                    meta = None
                    for line in reversed(res.stdout.splitlines()):
                        if line.startswith("AVATAR_JSON "):
                            meta = json.loads(line[len("AVATAR_JSON "):])
                            break
                    if meta is None:
                        raise RuntimeError("角色生成未返回元数据")
                self._send_json({"avatar": meta}, status=201)
            except (ValueError, FileNotFoundError) as exc:
                self._send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                traceback.print_exc()
                self._send_json({"error": str(exc)}, status=500)

        def _handle_avatar_upload_glb(self, query_str: str, length: int) -> None:
            if ext_avatars is None:
                self._send_json({"error": "外部角色库未初始化"}, status=500)
                return
            try:
                if length <= 0:
                    self._send_json({"error": "空上传：请选择 .glb 或 .vrm 模型文件。"}, status=400)
                    return
                if length > MAX_GLB_UPLOAD_BYTES:
                    self._send_json(
                        {"error": f"模型超过大小上限 ({MAX_GLB_UPLOAD_BYTES // (1024 * 1024)} MB)。"},
                        status=413,
                    )
                    return
                qs = parse_qs(query_str)
                fname = unquote((qs.get("filename") or ["model.glb"])[0])
                name = unquote((qs.get("name") or [""])[0])
                data = self.rfile.read(length)
                meta = ext_avatars.save_uploaded_glb(data, fname, name=name or None)
                self._send_json({"avatar": meta}, status=201)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                traceback.print_exc()
                self._send_json({"error": str(exc)}, status=500)

        def _handle_avatar_import_url(self, length: int) -> None:
            if ext_avatars is None:
                self._send_json({"error": "外部角色库未初始化"}, status=500)
                return
            try:
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))
                url = str(body.get("url", "")).strip()
                name = str(body.get("name", "")).strip() or None
                meta = ext_avatars.import_from_url(url, name=name)
                self._send_json({"avatar": meta}, status=201)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                traceback.print_exc()
                self._send_json({"error": str(exc)}, status=500)

        def _handle_transcode_mp4(self, raw: bytes) -> None:
            try:
                with tempfile.TemporaryDirectory(prefix="mlx_gnm_rec_") as tmp:
                    in_webm = Path(tmp) / "input.webm"
                    out_mp4 = Path(tmp) / "output.mp4"
                    in_webm.write_bytes(raw)
                    cmd = [
                        "ffmpeg", "-y", "-v", "error",
                        "-i", str(in_webm),
                        "-r", "30",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "fast",
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                        "-c:a", "aac", "-b:a", "192k",
                        "-movflags", "+faststart",
                        str(out_mp4),
                    ]
                    res = subprocess.run(cmd, capture_output=True, text=True)
                    if res.returncode != 0 or not out_mp4.exists():
                        raise RuntimeError(f"ffmpeg transcode failed: {res.stderr[-600:]}")
                    mp4_bytes = out_mp4.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(mp4_bytes)))
                self.send_header("Content-Disposition", 'attachment; filename="gnm_body_dance_compare.mp4"')
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(mp4_bytes)
            except Exception as exc:
                traceback.print_exc()
                self._send_json({"error": str(exc)}, status=500)

    return Handler
