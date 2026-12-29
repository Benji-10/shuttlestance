"""ShuttleStance local engine — localhost only, explicit origins, no shell execution."""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import DEFAULT_CONFIG, KEYPOINT_NAMES, MODEL_NAME, PIPELINE_VERSION, __version__
from .media import ingest_upload, probe_video, read_upload
from .paths import data_root as resolve_data_root
from .pipeline import Pipeline
from .store import Store


class ProcessConfig(BaseModel):
    lightweight_fps: float = Field(default=6.0, ge=2.0, le=15.0)
    pose_fps: float = Field(default=12.0, ge=2.0, le=30.0)
    person_confidence: float = Field(default=0.30, ge=0.05, le=0.9)
    keypoint_confidence: float = Field(default=0.25, ge=0.05, le=0.9)
    pre_rally_buffer: float = Field(default=1.0, ge=0.0, le=10.0)
    post_rally_buffer: float = Field(default=1.0, ge=0.0, le=10.0)
    max_interpolation_gap: float = Field(default=0.40, ge=0.0, le=1.0)
    rally_min_duration: float = Field(default=1.20, ge=0.3, le=10.0)
    rally_merge_gap: float = Field(default=1.00, ge=0.0, le=10.0)
    device: str = Field(default="auto", pattern="^(auto|cpu|cuda|gpu|0)$")
    expected_players: int = Field(default=2, ge=1, le=4)


class PairRequest(BaseModel):
    code: str = Field(min_length=4, max_length=64)


class RallyUpdate(BaseModel):
    start_ts: float | None = Field(default=None, ge=0)
    end_ts: float | None = Field(default=None, ge=0)
    confirm: bool = False


def create_app() -> FastAPI:
    data_root = resolve_data_root()
    local_dir = data_root / ".local"
    local_dir.mkdir(parents=True, exist_ok=True)
    token_file = local_dir / "engine-token"
    pairing_file = local_dir / "pairing-code"
    if not token_file.exists():
        token_file.write_text(secrets.token_urlsafe(32))
        token_file.chmod(0o600)
    if not pairing_file.exists():
        pairing_file.write_text(secrets.token_hex(4).upper())
        pairing_file.chmod(0o600)
    engine_token = token_file.read_text().strip()
    pairing_code = pairing_file.read_text().strip()
    allowed_origins = {
        value.strip() for value in os.environ.get(
            "SHUTTLESTANCE_ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
        ).split(",") if value.strip()
    }
    store = Store(data_root)
    store.recover_interrupted_jobs()
    pipeline = Pipeline(store, data_root)
    tickets: dict[str, float] = {}
    failed_pairs: dict[str, list[float]] = {}
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        loop = asyncio.get_running_loop()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shuttlestance-worker")
        app.state.executor = executor

        async def worker():
            while True:
                with lock:
                    row = store.db.execute(
                        "SELECT id FROM jobs WHERE status='queued' ORDER BY created_at LIMIT 1"
                    ).fetchone()
                if row:
                    job_id = row[0]
                    event = threading.Event()
                    pipeline.cancel_events[job_id] = event
                    await loop.run_in_executor(executor, pipeline.run, job_id)
                else:
                    await asyncio.sleep(0.5)

        task = asyncio.create_task(worker())
        yield
        task.cancel()
        executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="ShuttleStance Local Engine", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware, allow_origins=sorted(allowed_origins),
        allow_methods=["GET", "POST", "PATCH", "DELETE"], allow_headers=["Authorization", "Content-Type"],
    )

    def authenticate(authorization: str | None) -> None:
        if not authorization or not secrets.compare_digest(authorization, f"Bearer {engine_token}"):
            raise HTTPException(status_code=401, detail="Pair this browser with the local engine")

    def public_video(row: dict) -> dict:
        raw = json.loads(row.pop("metadata_json"))
        return {
            **row, "format": raw.get("format", {}),
            "streams": raw.get("streams", []),
        }

    def require_job(job_id: str) -> dict:
        job = store.job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.get("/api/health")
    def health():
        return {
            "status": "ok", "engine": "shuttlestance", "version": __version__,
            "pipeline_version": PIPELINE_VERSION, "storage": "local",
            "model_name": MODEL_NAME, "default_config": DEFAULT_CONFIG,
        }

    @app.post("/api/pair")
    def pair(body: PairRequest, request: Request):
        origin = request.headers.get("origin", "")
        if origin and origin not in allowed_origins:
            raise HTTPException(status_code=403, detail="Browser origin is not allowed")
        client = request.client.host if request.client else "unknown"
        now = time.time()
        attempts = [stamp for stamp in failed_pairs.get(client, []) if now - stamp < 60]
        if len(attempts) >= 8:
            raise HTTPException(status_code=429, detail="Too many pairing attempts")
        if not secrets.compare_digest(body.code.strip().upper(), pairing_code):
            failed_pairs[client] = [*attempts, now]
            raise HTTPException(status_code=401, detail="Invalid pairing code")
        failed_pairs.pop(client, None)
        return {"token": engine_token, "pipeline_version": PIPELINE_VERSION}

    @app.get("/api/videos")
    def videos(authorization: str | None = Header(default=None)):
        authenticate(authorization)
        return {"videos": [public_video(row) for row in store.list_videos()]}

    @app.post("/api/videos", status_code=201)
    async def upload_video(request: Request, file: UploadFile, authorization: str | None = Header(default=None)):
        authenticate(authorization)
        if not file.filename:
            raise HTTPException(status_code=400, detail="A filename is required")
        suffix = Path(file.filename).suffix.lower()
        if suffix not in {".mp4", ".mov"}:
            raise HTTPException(status_code=400, detail="Only MP4 and MOV files are supported")
        temporary_root = data_root / "tmp"
        temporary_root.mkdir(exist_ok=True)
        import tempfile
        descriptor, temporary_name = tempfile.mkstemp(suffix=suffix, dir=temporary_root)
        temporary = Path(temporary_name)
        size = 0
        try:
            with open(descriptor, "wb") as output:
                while chunk := await file.read(4 * 1024 * 1024):
                    size += len(chunk)
                    output.write(chunk)
            if size == 0:
                raise HTTPException(status_code=400, detail="The uploaded file is empty")
            video_id, metadata = ingest_upload(file.filename, temporary, data_root)
            existing = store.video(video_id)
            if not existing:
                store.execute(
                    """INSERT INTO videos(id,original_name,source_path,sha256,duration,width,height,
                       codec,pixel_format,average_fps,r_frame_rate,rotation,frame_count,metadata_json,created_at)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        video_id, Path(file.filename).name, metadata["source_path"], metadata["sha256"],
                        metadata["duration"], metadata["width"], metadata["height"], metadata["codec"],
                        metadata["pixel_format"], metadata["average_fps"], metadata["r_frame_rate"],
                        metadata["rotation"], metadata["frame_count"], metadata["metadata_json"], time.time(),
                    ),
                )
            return {"video": public_video(store.video(video_id))}
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        finally:
            temporary.unlink(missing_ok=True)

    @app.get("/api/videos/{video_id}")
    def get_video(video_id: str, authorization: str | None = Header(default=None)):
        authenticate(authorization)
        row = store.video(video_id)
        if not row:
            raise HTTPException(status_code=404, detail="Video not found")
        return {"video": public_video(row), "job": store.latest_job(video_id)}

    @app.post("/api/videos/{video_id}/media-ticket")
    def media_ticket(video_id: str, authorization: str | None = Header(default=None)):
        authenticate(authorization)
        if not store.video(video_id):
            raise HTTPException(status_code=404, detail="Video not found")
        ticket = secrets.token_urlsafe(24)
        tickets[ticket] = time.time() + 600
        return {"ticket": ticket, "expires_in": 600}

    @app.get("/api/videos/{video_id}/media")
    def video_media(video_id: str, ticket: str | None = None, authorization: str | None = Header(default=None)):
        if ticket:
            expiry = tickets.get(ticket)
            if not expiry or expiry < time.time():
                tickets.pop(ticket, None)
                raise HTTPException(status_code=401, detail="Media ticket expired")
        else:
            authenticate(authorization)
        row = store.video(video_id)
        if not row:
            raise HTTPException(status_code=404, detail="Video not found")
        path = data_root / row["source_path"]
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Local video file is unavailable at its registered path")
        return FileResponse(path, media_type="video/quicktime" if path.suffix == ".mov" else "video/mp4")

    @app.post("/api/videos/{video_id}/jobs", status_code=202)
    def start_job(video_id: str, config: ProcessConfig, authorization: str | None = Header(default=None)):
        authenticate(authorization)
        if not store.video(video_id):
            raise HTTPException(status_code=404, detail="Video not found")
        active = store.db.execute(
            "SELECT id FROM jobs WHERE video_id=? AND status IN ('running','queued')", (video_id,)
        ).fetchone()
        if active:
            raise HTTPException(status_code=409, detail="This video already has an active processing job")
        values = config.model_dump()
        job_id = secrets.token_hex(12)
        now = time.time()
        store.execute(
            """INSERT INTO jobs(id,video_id,status,stage,progress,message,config_json,created_at,updated_at)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            (job_id, video_id, "queued", "queued", 0, "Waiting for the local worker", json.dumps(values), now, now),
        )
        return {"job": store.job(job_id)}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str, authorization: str | None = Header(default=None)):
        authenticate(authorization)
        job = require_job(job_id)
        return {"job": job, "rallies": store.rallies(job_id)}

    @app.patch("/api/jobs/{job_id}/rallies/{rally_id}")
    def update_rally(job_id: str, rally_id: str, change: RallyUpdate, authorization: str | None = Header(default=None)):
        authenticate(authorization)
        job = require_job(job_id)
        if job["status"] in {"running", "queued"}:
            raise HTTPException(status_code=409, detail="Wait for the active job before editing rallies")
        rally = next((item for item in store.rallies(job_id) if item["id"] == rally_id), None)
        video = store.video(job["video_id"])
        if not rally or not video:
            raise HTTPException(status_code=404, detail="Rally not found")
        start = rally["start_ts"] if change.start_ts is None else change.start_ts
        end = rally["end_ts"] if change.end_ts is None else change.end_ts
        if change.start_ts is None and change.end_ts is None and change.confirm:
            store.execute(
                "UPDATE rallies SET review_status=? WHERE id=?",
                ("confirmed" if rally["review_status"] != "corrected" else "corrected", rally_id),
            )
            return {"job": store.job(job_id), "rally": next(item for item in store.rallies(job_id) if item["id"] == rally_id)}
        if start < 0 or end <= start or end > video["duration"] + 0.001:
            raise HTTPException(status_code=400, detail="Require 0 ≤ start < end ≤ video duration")
        for other in store.rallies(job_id):
            if other["id"] != rally_id and start < other["end_ts"] and end > other["start_ts"]:
                raise HTTPException(status_code=409, detail="Corrected rally overlaps another rally")
        config = {**DEFAULT_CONFIG, **json.loads(job["config_json"])}
        original_start = rally["original_start_ts"] if rally["original_start_ts"] is not None else rally["start_ts"]
        original_end = rally["original_end_ts"] if rally["original_end_ts"] is not None else rally["end_ts"]
        store.execute(
            """UPDATE rallies SET start_ts=?,end_ts=?,pose_start_ts=?,pose_end_ts=?,
               review_status='corrected',original_start_ts=?,original_end_ts=?,pose_status='pending' WHERE id=?""",
            (
                start, end, max(0.0, start - config["pre_rally_buffer"]),
                min(video["duration"], end + config["post_rally_buffer"]),
                original_start, original_end, rally_id,
            ),
        )
        (data_root / "jobs" / job_id / f"pose_{rally_id}.npz").unlink(missing_ok=True)
        (data_root / "jobs" / job_id / "pose_summary.json").unlink(missing_ok=True)
        store.update_job(
            job_id, status="queued", stage="pose", progress=0.44, error=None, completed_at=None,
            message="Refreshing pose after manual rally correction", attempt=job["attempt"] + 1,
        )
        return {"job": store.job(job_id), "rally": next(item for item in store.rallies(job_id) if item["id"] == rally_id)}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, authorization: str | None = Header(default=None)):
        authenticate(authorization)
        job = require_job(job_id)
        if job["status"] == "queued":
            store.update_job(job_id, status="cancelled", message="Processing cancelled before it started")
        elif job["status"] == "running":
            event = pipeline.cancel_events.get(job_id)
            if event:
                event.set()
        return {"job": store.job(job_id)}

    @app.post("/api/jobs/{job_id}/resume", status_code=202)
    def resume_job(job_id: str, authorization: str | None = Header(default=None)):
        authenticate(authorization)
        job = require_job(job_id)
        if job["status"] not in {"failed", "cancelled"}:
            raise HTTPException(status_code=409, detail="Only failed or cancelled jobs can be resumed")
        store.update_job(job_id, status="queued", error=None, message="Resuming from the latest checkpoint")
        return {"job": store.job(job_id)}

    @app.post("/api/jobs/{job_id}/reprocess-pose", status_code=202)
    def reprocess_pose(job_id: str, config: ProcessConfig | None = None, authorization: str | None = Header(default=None)):
        authenticate(authorization)
        job = require_job(job_id)
        if job["status"] in {"running", "queued"}:
            raise HTTPException(status_code=409, detail="Cannot reprocess an active job")
        merged = {**DEFAULT_CONFIG, **json.loads(job["config_json"])}
        if config:
            merged.update(config.model_dump(exclude_unset=True))
        for path in (data_root / "jobs" / job_id).glob("pose_*.npz"):
            path.unlink()
        summary = data_root / "jobs" / job_id / "pose_summary.json"
        summary.unlink(missing_ok=True)
        store.execute("UPDATE rallies SET pose_status='pending' WHERE job_id=?", (job_id,))
        video = store.video(job["video_id"])
        for rally in store.rallies(job_id):
            store.execute(
                "UPDATE rallies SET pose_start_ts=?,pose_end_ts=? WHERE id=?",
                (
                    max(0.0, rally["start_ts"] - merged["pre_rally_buffer"]),
                    min(video["duration"], rally["end_ts"] + merged["post_rally_buffer"]),
                    rally["id"],
                ),
            )
        store.update_job(
            job_id, status="queued", stage="pose", progress=0.44, error=None,
            message="Reprocessing pose from existing tracking checkpoints",
            config_json=json.dumps(merged), attempt=job["attempt"] + 1,
        )
        return {"job": store.job(job_id)}

    @app.get("/api/jobs/{job_id}/tracks")
    def get_tracks(job_id: str, authorization: str | None = Header(default=None)):
        authenticate(authorization)
        require_job(job_id)
        path = data_root / "jobs" / job_id / "lightweight.npz"
        if not path.exists():
            return {"tracks": []}
        with np.load(path) as data:
            rows = data["player_boxes"] if "player_boxes" in data else data["boxes"]
            selected = set(int(value) for value in data["selected_track_ids"]) if "selected_track_ids" in data else set()
            if selected:
                rows = rows[np.isin(rows[:, 1], list(selected))]
            tracks = [
                {"t": float(row[0]), "playerId": int(row[1]), "box": [float(x) for x in row[2:6]], "confidence": float(row[6])}
                for row in rows
            ]
        return {"tracks": tracks, "sample_fps": json.loads(require_job(job_id)["config_json"]).get("lightweight_fps", 6.0)}

    @app.get("/api/jobs/{job_id}/poses/{rally_id}")
    def get_poses(job_id: str, rally_id: str, authorization: str | None = Header(default=None)):
        authenticate(authorization)
        require_job(job_id)
        rally = next((r for r in store.rallies(job_id) if r["id"] == rally_id), None)
        if not rally:
            raise HTTPException(status_code=404, detail="Rally not found")
        path = data_root / "jobs" / job_id / f"pose_{rally_id}.npz"
        if not path.exists():
            return {"frames": [], "keypoint_names": KEYPOINT_NAMES}
        frames = []
        with np.load(path) as data:
            timestamps = data["timestamps"]
            player_ids = data["player_ids"]
            boxes = data["boxes"]
            states = data["states"]
            keypoints = data["keypoints"]
            raw = data["raw_keypoints"]
            for index, timestamp in enumerate(timestamps):
                frames.append({
                    "timestamp": float(timestamp), "playerId": int(player_ids[index]),
                    "detectionConfidence": float(boxes[index, 4]), "box": [float(x) for x in boxes[index, :4]],
                    "keypoints": [
                        {
                            "x": None if not np.isfinite(keypoints[index, j, 0]) else float(keypoints[index, j, 0]),
                            "y": None if not np.isfinite(keypoints[index, j, 1]) else float(keypoints[index, j, 1]),
                            "confidence": float(raw[index, j, 2]), "state": int(states[index, j]),
                        } for j in range(17)
                    ],
                })
        return {"frames": frames, "keypoint_names": KEYPOINT_NAMES}

    @app.get("/api/jobs/{job_id}/summary")
    def get_summary(job_id: str, authorization: str | None = Header(default=None)):
        authenticate(authorization)
        job = require_job(job_id)
        directory = data_root / "jobs" / job_id
        tracking_path = directory / "tracking_summary.json"
        pose_path = directory / "pose_summary.json"
        return {
            "tracking": json.loads(tracking_path.read_text()) if tracking_path.exists() else None,
            "pose": json.loads(pose_path.read_text()) if pose_path.exists() else None,
        }

    @app.delete("/api/videos/{video_id}")
    def delete_video(video_id: str, authorization: str | None = Header(default=None)):
        authenticate(authorization)
        row = store.video(video_id)
        if not row:
            raise HTTPException(status_code=404, detail="Video not found")
        active = store.db.execute(
            "SELECT id FROM jobs WHERE video_id=? AND status IN ('running','queued')", (video_id,)
        ).fetchone()
        if active:
            raise HTTPException(status_code=409, detail="Cancel processing before deleting this video")
        import shutil
        shutil.rmtree(data_root / "videos" / video_id, ignore_errors=True)
        for job in store.db.execute("SELECT id FROM jobs WHERE video_id=?", (video_id,)).fetchall():
            shutil.rmtree(data_root / "jobs" / job[0], ignore_errors=True)
        store.execute("DELETE FROM videos WHERE id=?", (video_id,))
        return {"deleted": video_id}

    @app.exception_handler(Exception)
    async def unhandled(request: Request, error: Exception):
        return JSONResponse(status_code=500, content={"detail": "Local engine error", "error": str(error)})

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    data_root = resolve_data_root()
    pairing = (data_root / ".local" / "pairing-code").read_text().strip()
    print("\n  ShuttleStance local engine")
    print(f"  Storage: {data_root}")
    print(f"  Browser pairing code: {pairing}")
    print("  Listening only on http://127.0.0.1:8765\n", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("SHUTTLESTANCE_PORT", os.environ.get("RALLYSCOPE_PORT", "8765"))), log_level="info")
