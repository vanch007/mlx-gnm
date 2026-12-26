"""Multi-project registry and isolated background video-import job manager for `mlx-gnm-studio`.

Owns:
  - Discovery and lifecycle of built-in + user-created projects under `outputs/studio_projects/`.
  - Single-worker FIFO job queue executing `mlx_gnm.mocap.project_builder` in a child process
    (zero Metal GPU contention with the live 60 FPS studio engine, instant clean cancellation).
  - Safe project renaming, deletion, thumbnail lookup, and strict path-traversal guards.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mlx_gnm.mocap.editor import GNMBodyMotionAsset

DEFAULT_PROJECTS_DIR = Path(__file__).resolve().parents[2] / "outputs" / "studio_projects"
DEFAULT_MANNEQUIN_ROOT = Path(os.environ.get("MLX_MANNEQUIN_ROOT", str(Path.home() / "mlx-mannequin")))
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mpg", ".mpeg"}
MAX_UPLOAD_BYTES = 1500 * 1024 * 1024  # 1.5 GB safety guard
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def _clean_project_name(raw: str | None, fallback: str = "未命名视频项目") -> str:
    txt = (raw or "").strip()
    txt = re.sub(r"[\r\n\t]+", " ", txt)[:64].strip()
    return txt or fallback


def _safe_ext(filename: str | None) -> str:
    ext = Path(filename or "video.mp4").suffix.lower()
    return ext if ext in ALLOWED_VIDEO_EXTS else ".mp4"


def _ensure_builtin_thumb(asset_path: Path, source_video: Path | None) -> Path | None:
    cand_thumb = asset_path.parent / "studio_thumb.jpg"
    if cand_thumb.exists():
        return cand_thumb
    if source_video and source_video.exists():
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", "1.0", "-i", str(source_video),
                    "-vframes", "1", "-vf", "scale=360:-2", "-q:v", "4",
                    str(cand_thumb),
                ],
                capture_output=True,
                timeout=10,
            )
            if cand_thumb.exists():
                return cand_thumb
        except Exception:
            pass
    prev = asset_path.parent / "gnm_compare_preview.png"
    return prev if prev.exists() else None


class StudioProjectManager:
    """Thread-safe multi-project registry + single-worker async video import orchestrator."""

    def __init__(
        self,
        default_asset_path: Path,
        default_audio_path: Path | None = None,
        projects_dir: Path | None = None,
        mannequin_root: Path = DEFAULT_MANNEQUIN_ROOT,
    ) -> None:
        self.projects_dir = Path(projects_dir or DEFAULT_PROJECTS_DIR)
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.mannequin_root = Path(mannequin_root)
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._job_procs: dict[str, subprocess.Popen[str]] = {}
        self._queue: queue.Queue[str] = queue.Queue()

        # Register built-in default project without modifying its original folder
        self.default_project = self._build_default_meta(default_asset_path, default_audio_path)

        self._worker = threading.Thread(target=self._worker_loop, name="gnm-import-worker", daemon=True)
        self._worker.start()

    def _build_default_meta(self, asset_path: Path, audio_path: Path | None) -> dict[str, Any]:
        asset = GNMBodyMotionAsset.load(asset_path)
        src_vid = audio_path
        if src_vid is None and asset.camera_meta and asset.camera_meta.get("source_video"):
            cand = Path(str(asset.camera_meta["source_video"]))
            if cand.exists():
                src_vid = cand
        thumb = _ensure_builtin_thumb(asset_path, src_vid)
        has_face = bool((asset.metrics or {}).get("gnm_face_fusion"))
        has_foot = bool((asset.metrics or {}).get("foot_contact_lock", {}).get("applied"))
        return {
            "id": "default",
            "name": "默认示例 · 古风旗袍舞",
            "builtin": True,
            "created_at": datetime.fromtimestamp(asset_path.stat().st_mtime, tz=timezone.utc).isoformat(),
            "source_filename": src_vid.name if src_vid else asset_path.name,
            "asset_path": str(asset_path),
            "source_video": str(src_vid) if src_vid else None,
            "thumb_path": str(thumb) if thumb else None,
            "num_frames": int(asset.num_frames),
            "fps": round(float(asset.fps), 2),
            "duration_s": round(float(asset.num_frames / max(asset.fps, 1e-3)), 2),
            "width": int((asset.camera_meta or {}).get("width", 576)),
            "height": int((asset.camera_meta or {}).get("height", 1024)),
            "has_audio": bool(src_vid and src_vid.exists()),
            "has_face_fusion": has_face,
            "has_foot_lock": has_foot,
            "quality": "standard",
        }

    def list_projects(self) -> list[dict[str, Any]]:
        user_projs: list[dict[str, Any]] = []
        if self.projects_dir.exists():
            for child in self.projects_dir.iterdir():
                if not child.is_dir():
                    continue
                meta_file = child / "project.json"
                if not meta_file.exists():
                    continue
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    asset_p = Path(meta.get("asset_path", ""))
                    if not asset_p.exists():
                        continue
                    meta["id"] = str(meta.get("id") or child.name)
                    meta["builtin"] = False
                    meta["has_thumb"] = bool(meta.get("thumb_path") and Path(meta["thumb_path"]).exists())
                    user_projs.append(meta)
                except Exception:
                    continue
        user_projs.sort(key=lambda m: str(m.get("created_at", "")), reverse=True)
        default_copy = dict(self.default_project)
        default_copy["has_thumb"] = bool(default_copy.get("thumb_path") and Path(default_copy["thumb_path"]).exists())
        return [default_copy, *user_projs]

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        if not _SAFE_ID_RE.match(project_id):
            return None
        for p in self.list_projects():
            if p["id"] == project_id:
                return p
        return None

    def get_thumb_path(self, project_id: str) -> Path | None:
        proj = self.get_project(project_id)
        if not proj or not proj.get("thumb_path"):
            return None
        tp = Path(proj["thumb_path"])
        return tp if tp.exists() else None

    def rename_project(self, project_id: str, new_name: str) -> dict[str, Any]:
        if project_id == "default":
            raise ValueError("默认示例项目不支持重命名。")
        if not _SAFE_ID_RE.match(project_id):
            raise ValueError("无效的项目 ID。")
        pdir = (self.projects_dir / project_id).resolve()
        if pdir.parent != self.projects_dir.resolve() or not (pdir / "project.json").exists():
            raise FileNotFoundError(f"未找到项目: {project_id}")
        clean = _clean_project_name(new_name)
        meta_file = pdir / "project.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        meta["name"] = clean
        tmp = pdir / "project.json.tmp"
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(meta_file)
        return meta

    def delete_project(self, project_id: str) -> None:
        if project_id == "default":
            raise ValueError("默认示例项目不可删除。")
        if not _SAFE_ID_RE.match(project_id):
            raise ValueError("无效的项目 ID。")
        with self._lock:
            for job in self._jobs.values():
                if job["project_id"] == project_id and job["status"] in ("queued", "running"):
                    raise ValueError("该项目正在构建中，请先取消任务。")
        pdir = (self.projects_dir / project_id).resolve()
        if pdir.parent != self.projects_dir.resolve() or not pdir.exists():
            raise FileNotFoundError(f"未找到项目: {project_id}")
        shutil.rmtree(pdir)

    def prepare_upload_target(self, filename: str | None) -> tuple[str, Path, Path]:
        """Allocate a fresh `project_id`, directory, and streaming upload destination."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        project_id = f"proj_{ts}_{uuid.uuid4().hex[:4]}"
        pdir = self.projects_dir / project_id
        pdir.mkdir(parents=True, exist_ok=True)
        raw_path = pdir / f"_upload_raw{_safe_ext(filename)}"
        return project_id, pdir, raw_path

    def submit_import_job(
        self,
        *,
        raw_video: Path,
        project_id: str | None = None,
        project_dir: Path | None = None,
        name: str | None = None,
        source_filename: str | None = None,
        fps: float = 30.0,
        start_sec: float = 0.0,
        max_seconds: float = 0.0,
        fuse_face: bool = True,
        foot_lock: bool = True,
        hand_refine: bool = False,
        quality: str = "standard",
    ) -> dict[str, Any]:
        raw_video = Path(raw_video).expanduser().resolve()
        if not raw_video.exists() or not raw_video.is_file():
            raise FileNotFoundError(f"找不到视频文件: {raw_video}")
        if raw_video.stat().st_size == 0:
            raise ValueError("视频文件为空。")
        if project_id is None or project_dir is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            project_id = f"proj_{ts}_{uuid.uuid4().hex[:4]}"
            project_dir = self.projects_dir / project_id
            project_dir.mkdir(parents=True, exist_ok=True)

        src_name = source_filename or raw_video.name
        clean_name = _clean_project_name(name, fallback=Path(src_name).stem or project_id)
        job_id = f"job_{uuid.uuid4().hex[:8]}"
        now = time.time()
        job: dict[str, Any] = {
            "id": job_id,
            "project_id": project_id,
            "project_dir": str(project_dir),
            "raw_video": str(raw_video),
            "name": clean_name,
            "source_filename": src_name,
            "options": {
                "fps": float(fps),
                "start_sec": max(0.0, float(start_sec)),
                "max_seconds": max(0.0, float(max_seconds)),
                "fuse_face": bool(fuse_face),
                "foot_lock": bool(foot_lock),
                "hand_refine": bool(hand_refine),
                "quality": "fast" if str(quality).lower() == "fast" else "standard",
            },
            "status": "queued",
            "stage": "queued",
            "progress": 0.0,
            "message": "任务已入队，等待 Apple Silicon GPU 开始处理...",
            "logs": ["[队列] 已接收视频，准备开始处理"],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "started_ts": now,
            "elapsed_s": 0.0,
            "error": None,
            "project": None,
        }
        with self._lock:
            self._jobs[job_id] = job
        self._queue.put(job_id)
        return self._public_job(job)

    def _public_job(self, job: dict[str, Any]) -> dict[str, Any]:
        out = {
            k: v
            for k, v in job.items()
            if k not in ("project_dir", "raw_video", "started_ts")
        }
        if job["status"] in ("queued", "running"):
            out["elapsed_s"] = round(time.time() - float(job["started_ts"]), 1)
        if job["status"] == "queued":
            running = next((j for j in self._jobs.values() if j["status"] == "running"), None)
            if running is not None:
                out["message"] = f"排队等待中：前方「{running['name']}」正在运行 ({running['progress']:.0f}%)..."
        out["logs"] = list(job["logs"][-25:])
        return out

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j["created_at"], reverse=True)
            return [self._public_job(j) for j in jobs[:12]]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return self._public_job(j) if j else None

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise FileNotFoundError(f"未找到任务: {job_id}")
            if job["status"] in ("completed", "failed", "cancelled"):
                return self._public_job(job)
            job["status"] = "cancelled"
            job["stage"] = "cancelled"
            job["message"] = "用户已取消该导入任务"
            job["elapsed_s"] = round(time.time() - float(job["started_ts"]), 1)
            proc = self._job_procs.get(job_id)
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        # Clean up partial build directory on cancellation
        pdir = Path(job["project_dir"]).resolve()
        if pdir.parent == self.projects_dir.resolve() and pdir.exists():
            shutil.rmtree(pdir, ignore_errors=True)
        return self.get_job(job_id) or {}

    def _worker_loop(self) -> None:
        while True:
            job_id = self._queue.get()
            try:
                self._run_job(job_id)
            except Exception as exc:
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job and job["status"] != "cancelled":
                        job["status"] = "failed"
                        job["stage"] = "failed"
                        job["error"] = str(exc)
                        job["message"] = f"构建失败: {exc}"
                        job["elapsed_s"] = round(time.time() - float(job["started_ts"]), 1)
            finally:
                self._queue.task_done()

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job["status"] == "cancelled":
                return
            job["status"] = "running"
            job["stage"] = "normalize"
            job["progress"] = 1.0
            job["started_ts"] = time.time()
            job["message"] = "正在启动纯 MLX 动作捕捉流水线..."
            opts = dict(job["options"])
            pdir = Path(job["project_dir"])
            raw_video = Path(job["raw_video"])
            project_id = job["project_id"]
            name = job["name"]
            src_name = job["source_filename"]

        cmd = [
            sys.executable,
            "-m", "mlx_gnm.mocap.project_builder",
            "--raw-video", str(raw_video),
            "--project-dir", str(pdir),
            "--project-id", project_id,
            "--name", name,
            "--source-filename", src_name,
            "--fps", str(opts["fps"]),
            "--start-sec", str(opts["start_sec"]),
            "--max-seconds", str(opts["max_seconds"]),
            "--quality", str(opts["quality"]),
            "--mannequin-root", str(self.mannequin_root),
        ]
        if not opts["fuse_face"]:
            cmd.append("--no-face")
        if not opts["foot_lock"]:
            cmd.append("--no-foot-lock")
        if opts["hand_refine"]:
            cmd.append("--stage1-hand-refine")
        else:
            cmd.append("--no-hand-refine")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        with self._lock:
            self._job_procs[job_id] = proc

        tail_err: list[str] = []
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("PROGRESS "):
                try:
                    ev = json.loads(line[len("PROGRESS "):])
                    with self._lock:
                        if job["status"] == "cancelled":
                            break
                        job["stage"] = str(ev.get("stage", job["stage"]))
                        job["progress"] = float(ev.get("pct", job["progress"]))
                        msg = str(ev.get("msg", ""))
                        if msg:
                            job["message"] = msg
                            if not job["logs"] or job["logs"][-1] != msg:
                                job["logs"].append(msg)
                                if len(job["logs"]) > 40:
                                    job["logs"] = job["logs"][-40:]
                    continue
                except Exception:
                    pass
            tail_err.append(line)
            if len(tail_err) > 25:
                tail_err.pop(0)

        rc = proc.wait()
        with self._lock:
            self._job_procs.pop(job_id, None)
            if job["status"] == "cancelled":
                return
            job["elapsed_s"] = round(time.time() - float(job["started_ts"]), 1)
            meta_file = pdir / "project.json"
            if rc == 0 and meta_file.exists():
                proj_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                job["status"] = "completed"
                job["stage"] = "done"
                job["progress"] = 100.0
                job["project"] = proj_meta
                job["message"] = f"项目「{proj_meta['name']}」已就绪，共 {proj_meta['num_frames']} 帧"
            else:
                err_msg = "\n".join(tail_err[-6:]) or f"子进程异常退出 (code={rc})"
                job["status"] = "failed"
                job["stage"] = "failed"
                job["error"] = err_msg
                job["message"] = f"创建失败: {err_msg.splitlines()[-1][:140]}"
                if pdir.parent == self.projects_dir.resolve() and pdir.exists():
                    shutil.rmtree(pdir, ignore_errors=True)
