"""FFmpeg ingestion and timestamp-safe video decoding."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

ALLOWED_SUFFIXES = {".mp4", ".mov"}


def run_json(command: list[str]) -> dict:
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def probe_video(path: Path) -> dict:
    raw = run_json([
        "ffprobe", "-v", "error", "-show_format", "-show_streams",
        "-of", "json", str(path),
    ])
    video_streams = [s for s in raw.get("streams", []) if s.get("codec_type") == "video"]
    if not video_streams:
        raise ValueError("The file does not contain a video stream")
    stream = video_streams[0]
    duration = float(raw.get("format", {}).get("duration") or stream.get("duration") or 0)
    if duration <= 0:
        raise ValueError("Video duration could not be determined")

    def number(value, default=0.0):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def rate(value):
        try:
            numerator, denominator = str(value).split("/")
            return float(numerator) / float(denominator) if float(denominator) else 0.0
        except (ValueError, ZeroDivisionError, TypeError):
            return number(value)

    raw["format"].pop("filename", None)
    return {
        "duration": duration,
        "width": int(stream.get("width", 0)),
        "height": int(stream.get("height", 0)),
        "codec": stream.get("codec_name", "unknown"),
        "pixel_format": stream.get("pix_fmt", "unknown"),
        "average_fps": rate(stream.get("avg_frame_rate", "0/1")),
        "r_frame_rate": stream.get("r_frame_rate", "0/1"),
        "rotation": number(stream.get("rotation", 0)),
        "frame_count": int(number(stream.get("nb_frames"), 0)) or None,
        "metadata_json": json.dumps(raw),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_frame_timestamps(path: Path) -> np.ndarray:
    """Read presentation timestamps without assuming a constant frame rate.

    The compact output is parsed incrementally to avoid holding a huge JSON document.
    """
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_frames", "-show_entries", "frame=best_effort_timestamp_time",
        "-of", "compact=p=0:nk=0", str(path),
    ]
    timestamps: list[float] = []
    pattern = re.compile(r"best_effort_timestamp_time=([0-9.eE+-]+)")
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
        assert process.stdout is not None
        for line in process.stdout:
            match = pattern.search(line)
            if match:
                try:
                    timestamps.append(float(match.group(1)))
                except ValueError:
                    pass
        stderr = process.stderr.read() if process.stderr else ""
        if process.wait() != 0:
            raise RuntimeError(f"Could not read frame timestamps: {stderr[-500:]}")
    values = np.asarray(timestamps, dtype=np.float64)
    if values.size == 0:
        raise ValueError("No video frame timestamps were found")
    return values


def ingest_upload(upload_filename: str, source: Path, data_root: Path) -> tuple[str, dict]:
    suffix = Path(upload_filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ValueError("Only MP4 and MOV files are supported in this milestone")
    metadata = probe_video(source)
    digest = sha256_file(source)
    # Content addressing prevents accidental duplicate imports while retaining a UUID.
    video_id = hashlib.sha256(digest.encode("ascii")).hexdigest()[:24]
    destination_dir = data_root / "videos" / video_id
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"original{suffix}"
    if destination.exists() and sha256_file(destination) != digest:
        raise RuntimeError("Storage conflict: video ID already contains different footage")
    if not destination.exists():
        shutil.copyfile(source, destination)
        shutil.copystat(source, destination, follow_symlinks=True)
    return video_id, {**metadata, "sha256": digest, "source_path": str(destination.relative_to(data_root))}


class VideoReader:
    """Sequential reader aligned to FFprobe presentation timestamps."""
    def __init__(self, path: Path, timestamps: np.ndarray):
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise RuntimeError(f"OpenCV could not open {path.name}")
        self.timestamps = timestamps
        self.frame_index = 0

    def read(self) -> Iterator[tuple[int, float, np.ndarray]]:
        while True:
            ok, frame = self.capture.read()
            if not ok:
                break
            fallback = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            timestamp = (
                float(self.timestamps[self.frame_index])
                if self.frame_index < len(self.timestamps) else fallback
            )
            yield self.frame_index, timestamp, frame
            self.frame_index += 1

    def release(self) -> None:
        self.capture.release()


def read_upload(temp_root: Path, filename: str, chunks: Iterator[bytes]) -> Path:
    temp_root.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(suffix=Path(filename).suffix.lower(), dir=temp_root)
    try:
        with open(fd, "wb") as output:
            for chunk in chunks:
                output.write(chunk)
    except Exception:
        Path(name).unlink(missing_ok=True)
        raise
    return Path(name)
