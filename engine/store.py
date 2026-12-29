"""SQLite metadata and atomic job state changes."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id TEXT PRIMARY KEY,
    original_name TEXT NOT NULL,
    source_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    duration REAL NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    codec TEXT NOT NULL,
    pixel_format TEXT NOT NULL,
    average_fps REAL NOT NULL,
    r_frame_rate TEXT NOT NULL,
    rotation REAL NOT NULL DEFAULT 0,
    frame_count INTEGER,
    metadata_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    stage TEXT NOT NULL,
    progress REAL NOT NULL,
    message TEXT NOT NULL,
    error TEXT,
    config_json TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    completed_at REAL,
    model_name TEXT,
    model_sha256 TEXT,
    pipeline_version TEXT,
    device TEXT
);
CREATE TABLE IF NOT EXISTS rallies (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    rally_index INTEGER NOT NULL,
    start_ts REAL NOT NULL,
    end_ts REAL NOT NULL,
    pose_start_ts REAL NOT NULL,
    pose_end_ts REAL NOT NULL,
    confidence REAL NOT NULL,
    boundary_confidence REAL NOT NULL,
    evidence_json TEXT NOT NULL,
    pose_status TEXT NOT NULL,
    review_status TEXT NOT NULL DEFAULT 'candidate',
    original_start_ts REAL,
    original_end_ts REAL,
    UNIQUE(job_id, rally_index)
);
CREATE INDEX IF NOT EXISTS jobs_video_idx ON jobs(video_id);
"""


class Store:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        legacy_db = root / "rallyscope.sqlite3"
        self.db_path = legacy_db if legacy_db.exists() else root / "shuttlestance.sqlite3"
        self.db = sqlite3.connect(self.db_path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        columns = {row["name"] for row in self.db.execute("PRAGMA table_info(rallies)")}
        if "review_status" not in columns:
            self.db.execute("ALTER TABLE rallies ADD COLUMN review_status TEXT NOT NULL DEFAULT 'candidate'")
        if "original_start_ts" not in columns:
            self.db.execute("ALTER TABLE rallies ADD COLUMN original_start_ts REAL")
        if "original_end_ts" not in columns:
            self.db.execute("ALTER TABLE rallies ADD COLUMN original_end_ts REAL")
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self.db:
            return self.db.execute(sql, params)

    def video(self, video_id: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT * FROM videos WHERE id=?", (video_id,)).fetchone()
        return dict(row) if row else None

    def list_videos(self) -> list[dict[str, Any]]:
        rows = self.db.execute(
            """SELECT v.*, j.status AS latest_status, j.progress AS latest_progress,
                      j.stage AS latest_stage, j.message AS latest_message
               FROM videos v LEFT JOIN jobs j ON j.id = (
                   SELECT id FROM jobs WHERE video_id=v.id ORDER BY created_at DESC LIMIT 1
               ) ORDER BY v.created_at DESC"""
        ).fetchall()
        return [dict(row) for row in rows]

    def latest_job(self, video_id: str) -> dict[str, Any] | None:
        row = self.db.execute(
            "SELECT * FROM jobs WHERE video_id=? ORDER BY created_at DESC LIMIT 1", (video_id,)
        ).fetchone()
        return dict(row) if row else None

    def job(self, job_id: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return dict(row) if row else None

    def update_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = time.time()
        assignments = ",".join(f"{key}=?" for key in fields)
        self.execute(f"UPDATE jobs SET {assignments} WHERE id=?", (*fields.values(), job_id))

    def set_rallies(self, job_id: str, rallies: list[dict[str, Any]]) -> None:
        self.execute("DELETE FROM rallies WHERE job_id=?", (job_id,))
        self.db.executemany(
            """INSERT INTO rallies(id,job_id,rally_index,start_ts,end_ts,pose_start_ts,
               pose_end_ts,confidence,boundary_confidence,evidence_json,pose_status,
               review_status,original_start_ts,original_end_ts)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [
                (
                    r["id"], job_id, r["index"], r["start_ts"], r["end_ts"],
                    r["pose_start_ts"], r["pose_end_ts"], r["confidence"],
                    r["boundary_confidence"], json.dumps(r["evidence"]), r["pose_status"],
                    r.get("review_status", "candidate"), r.get("original_start_ts"), r.get("original_end_ts"),
                )
                for r in rallies
            ],
        )
        self.db.commit()

    def rallies(self, job_id: str) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT * FROM rallies WHERE job_id=? ORDER BY rally_index", (job_id,)
        ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["index"] = item.pop("rally_index")
            item["evidence"] = json.loads(item.pop("evidence_json"))
            result.append(item)
        return result

    def recover_interrupted_jobs(self) -> None:
        self.execute(
            "UPDATE jobs SET status='queued', message='Resuming interrupted job', updated_at=? "
            "WHERE status='running'",
            (time.time(),),
        )
