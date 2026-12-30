"""Rally trimming and export.

Every FFmpeg/FFprobe call is an argument list executed without a shell. Exports
are cut from the preserved original, which is never modified. Two qualities:

* ``accurate``  — re-encode (libx264/AAC). Cuts land on the exact requested
                  presentation timestamps.
* ``fast``      — stream copy. Each cut starts at the keyframe at or before the
                  requested start and ends at least at the requested end, so the
                  rally is always fully contained but the clip may be longer.

The actual exported intervals are measured after cutting and recorded in the
manifest, so a clip never claims a precision it does not have.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import PIPELINE_VERSION, __version__
from .media import probe_video, sha256_file
from .store import Store

SEGMENT_PROGRESS_SHARE = 0.9


class ExportCancelled(Exception):
    """The user cancelled the export, or the engine is shutting down."""


class ExportError(RuntimeError):
    """The export could not be produced; the message is safe to show to the user."""


def parse_progress_time(value: str) -> float:
    """Parse ffmpeg ``-progress`` ``out_time`` values such as ``00:00:03.520000``."""
    parts = value.strip().split(":")
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        return 0.0
    if len(parts) > 3:
        return 0.0
    total = 0.0
    for number in numbers:
        total = total * 60 + number
    return total


def keyframe_times(path: Path) -> list[float]:
    """Presentation timestamps of video keyframes, read from packet flags without decoding."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets",
         "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        raise ExportError("FFprobe could not read keyframe positions from the video")
    times: list[float] = []
    for line in result.stdout.splitlines():
        fields = line.strip().rstrip(",").split(",")
        if len(fields) < 2 or "K" not in fields[1]:
            continue
        try:
            times.append(float(fields[0]))
        except ValueError:
            continue
    if not times:
        raise ExportError("The video reports no keyframes; use the accurate export quality")
    return sorted(set(times))


def align_to_keyframe(start: float, keyframes: list[float]) -> float:
    """Latest keyframe at or before ``start``: the earliest usable stream-copy cut point."""
    earlier = [stamp for stamp in keyframes if stamp <= start + 1e-6]
    if earlier:
        return earlier[-1]
    return keyframes[0]


def video_pts_range(path: Path) -> tuple[float, float]:
    """First and last presentation timestamps of the video packets in ``path`` (no decoding).

    Stream copy applies ``-t`` to decode timestamps, so a copied cut can end a few frames after
    the requested end. Reporting the real last frame keeps the manifest honest.
    """
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=False,
    )
    stamps: list[float] = []
    for line in result.stdout.splitlines():
        try:
            stamps.append(float(line.strip().rstrip(",")))
        except ValueError:
            continue
    if not stamps:
        raise ExportError("The exported segment contains no video frames")
    return min(stamps), max(stamps)


def safe_stem(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem).strip("._")
    return cleaned[:60] or "video"


def public_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """JSON-safe copy of segment records (drops local filesystem paths)."""
    return [{key: value for key, value in segment.items() if key != "path"} for segment in segments]


class ExportRunner:
    def __init__(self, store: Store, data_root: Path):
        self.store = store
        self.data_root = data_root
        self.cancel_events: dict[str, threading.Event] = {}
        self._processes: dict[str, subprocess.Popen] = {}
        self._keyframe_cache: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ worker
    def run(self, export_id: str) -> None:
        record = self.store.export(export_id)
        if not record:
            return
        directory = self.data_root / "exports" / export_id
        with self._lock:
            event = self.cancel_events.setdefault(export_id, threading.Event())
        try:
            self._run(record, directory, event)
        except ExportCancelled:
            self._cleanup_partials(directory)
            self.store.update_export(
                export_id, status="cancelled", message="Export cancelled", completed_at=time.time(),
            )
        except Exception as error:  # noqa: BLE001 - every failure is recorded on the export row
            self._cleanup_partials(directory)
            message = str(error) if isinstance(error, ExportError) else f"Export failed: {error}"
            self.store.update_export(
                export_id, status="failed", error=message, message="Export failed", completed_at=time.time(),
            )
        finally:
            with self._lock:
                self._processes.pop(export_id, None)
                self.cancel_events.pop(export_id, None)

    def cancel(self, export_id: str) -> None:
        with self._lock:
            event = self.cancel_events.get(export_id)
            process = self._processes.get(export_id)
        if event:
            event.set()
        if process and process.poll() is None:
            process.kill()

    def shutdown(self) -> None:
        with self._lock:
            events = list(self.cancel_events.values())
            processes = list(self._processes.values())
        for event in events:
            event.set()
        for process in processes:
            if process.poll() is None:
                process.kill()

    # ----------------------------------------------------------------- pipeline
    def _run(self, record: dict[str, Any], directory: Path, event: threading.Event) -> None:
        job = self.store.job(record["job_id"])
        video = self.store.video(record["video_id"])
        if not job or not video:
            raise ExportError("The exported job or video no longer exists")
        source = self.data_root / video["source_path"]
        if not source.is_file():
            raise ExportError("Local video file is unavailable at its registered path")
        rallies = {rally["id"]: rally for rally in self.store.rallies(job["id"])}
        if any(rally_id not in rallies for rally_id in record["rally_ids"]):
            raise ExportError("A selected rally no longer exists on this job")
        selected = sorted((rallies[rally_id] for rally_id in record["rally_ids"]), key=lambda r: r["index"])
        accurate = record["quality"] == "accurate"
        duration = float(video["duration"])
        offset = self._start_offset(video)
        frame_duration = 1.0 / float(video["average_fps"]) if video["average_fps"] else 1.0 / 25.0
        keyframes = [] if accurate else self._keyframes(source)
        directory.mkdir(parents=True, exist_ok=True)
        self._cleanup_partials(directory)
        index = self._load_segment_index(directory)

        total = sum(min(duration, float(r["end_ts"])) - max(0.0, float(r["start_ts"])) for r in selected)
        segments: list[dict[str, Any]] = []
        done = 0.0
        self.store.update_export(
            export_id=record["id"], status="running", progress=0, error=None,
            message=f"Cutting rally 1 of {len(selected)}",
        )
        for number, rally in enumerate(selected, start=1):
            start = max(0.0, float(rally["start_ts"]))
            end = min(duration, float(rally["end_ts"]))
            if end <= start:
                raise ExportError(f"Rally {rally['index']} has an empty interval")
            cut_start = start if accurate else align_to_keyframe(start, keyframes)
            # One frame of tolerance keeps the frame displaying at `end` inside a stream-copied cut.
            cut_duration = end - cut_start + (0.0 if accurate else frame_duration)
            expected = {
                "rally_id": rally["id"], "start": start, "end": end, "cut_start": cut_start,
                "cut_duration": cut_duration, "quality": record["quality"],
            }
            target = directory / f"segment_{number:02d}.mp4"
            if index.get(str(number)) != expected or not target.exists():
                self._cut(event, record["id"], source, video, target, offset + cut_start, cut_duration, accurate)
                index[str(number)] = expected
                self._save_segment_index(directory, index)
            first_pts, last_pts = video_pts_range(target)
            segments.append({
                "rally_id": rally["id"], "index": rally["index"],
                "review_status": rally["review_status"], "confidence": rally["confidence"],
                "boundary_confidence": rally["boundary_confidence"],
                "requested_start_ts": start, "requested_end_ts": end,
                "exported_start_ts": cut_start, "exported_end_ts": cut_start + (last_pts - first_pts) + frame_duration,
                "file": self._segment_name(number, start, end), "path": target,
            })
            done += end - start
            self.store.update_export(
                export_id=record["id"], progress=SEGMENT_PROGRESS_SHARE * done / total,
                message=f"Cut rally {number} of {len(selected)}",
                intervals_json=json.dumps(public_segments(segments)),
            )

        self._check_cancel(event)
        self.store.update_export(export_id=record["id"], message="Assembling the export")
        stem = safe_stem(video["original_name"])
        count = len(segments)
        merged = record["mode"] == "merged"
        extension = "mp4" if merged else "zip"
        filename = f"{stem}_{count}-rally_{record['mode']}_{record['quality']}.{extension}"
        output = directory / f"output.{extension}"
        output.unlink(missing_ok=True)
        if merged:
            if count == 1:
                shutil.copyfile(segments[0]["path"], output)
            else:
                self._concat(event, record["id"], [segment["path"] for segment in segments], output)
            output_duration = float(probe_video(output)["duration"])
            for segment in segments:
                segment["file"] = None
        else:
            self._check_cancel(event)
            output_duration = sum(s["exported_end_ts"] - s["exported_start_ts"] for s in segments)
            with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
                for segment in segments:
                    archive.write(segment["path"], arcname=segment["file"])
                # An archive cannot contain its own hash; the sidecar manifest records it.
                archive.writestr("manifest.json", json.dumps(
                    self._manifest(job, video, record, filename, segments, output_duration, None), indent=2
                ))
        digest = sha256_file(output)
        (directory / "manifest.json").write_text(json.dumps(
            self._manifest(job, video, record, filename, segments, output_duration, digest), indent=2
        ))
        self.store.update_export(
            export_id=record["id"], status="completed", progress=1, error=None, message="Export ready",
            output_path=str(output.relative_to(self.data_root)), output_size=output.stat().st_size,
            output_duration=output_duration, filename=filename, sha256=digest,
            intervals_json=json.dumps(public_segments(segments)), completed_at=time.time(),
        )

    # ------------------------------------------------------------------ helpers
    def _cut(self, event: threading.Event, export_id: str, source: Path, video: dict[str, Any],
             target: Path, seek: float, duration: float, accurate: bool) -> None:
        temporary = target.with_name(target.stem + ".tmp.mp4")
        common = ["-hide_banner", "-nostdin", "-y", "-ss", f"{seek:.6f}", "-i", str(source),
                  "-t", f"{duration:.6f}", "-map", "0:v:0", "-map", "0:a:0?"]
        if accurate:
            arguments = ["ffmpeg", *common,
                         "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                         "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart"]
            if int(video["width"]) % 2 or int(video["height"]) % 2:
                arguments += ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"]
        else:
            arguments = ["ffmpeg", *common, "-c", "copy", "-avoid_negative_ts", "make_zero",
                         "-movflags", "+faststart"]
        arguments.append(str(temporary))
        self._execute(event, export_id, arguments, temporary, duration)
        temporary.replace(target)

    def _concat(self, event: threading.Event, export_id: str, segments: list[Path], output: Path) -> None:
        listing = output.with_name("concat.txt")
        listing.write_text("".join(f"file '{path.name}'\n" for path in segments))
        temporary = output.with_name("output.tmp.mp4")
        self._execute(event, export_id, [
            "ffmpeg", "-hide_banner", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", listing.name,
            "-c", "copy", "-movflags", "+faststart", temporary.name,
        ], temporary, 0.0, cwd=output.parent)
        temporary.replace(output)

    def _execute(self, event: threading.Event, export_id: str, arguments: list[str], temporary: Path,
                 duration: float, cwd: Path | None = None) -> None:
        """Run ffmpeg with machine-readable progress; the output is only kept when it exits cleanly."""
        self._check_cancel(event)
        log_path = temporary.with_suffix(".log")
        command = arguments[:1] + ["-progress", "pipe:1", "-nostats", "-loglevel", "error"] + arguments[1:]
        with log_path.open("wb") as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log, cwd=cwd, text=True)
            with self._lock:
                self._processes[export_id] = process
            try:
                assert process.stdout is not None
                for line in process.stdout:
                    if duration > 0 and line.startswith("out_time="):
                        elapsed = parse_progress_time(line[len("out_time="):])
                        self.store.update_export(
                            export_id=export_id, message=f"Encoding {elapsed:.1f} of {duration:.1f} s",
                        )
                    if event.is_set():
                        process.kill()
                code = process.wait()
            finally:
                with self._lock:
                    self._processes.pop(export_id, None)
                if process.stdout:
                    process.stdout.close()
        if event.is_set():
            raise ExportCancelled()
        if code != 0:
            raise ExportError(self._ffmpeg_error(log_path))
        log_path.unlink(missing_ok=True)

    @staticmethod
    def _ffmpeg_error(log_path: Path) -> str:
        try:
            lines = [line.strip() for line in log_path.read_text(errors="replace").splitlines() if line.strip()]
        except OSError:
            lines = []
        return lines[-1] if lines else "FFmpeg failed without an error message"

    @staticmethod
    def _check_cancel(event: threading.Event) -> None:
        if event.is_set():
            raise ExportCancelled()

    @staticmethod
    def _cleanup_partials(directory: Path) -> None:
        if not directory.exists():
            return
        for path in directory.glob("*.tmp.*"):
            path.unlink(missing_ok=True)

    @staticmethod
    def _load_segment_index(directory: Path) -> dict[str, Any]:
        path = directory / "segments.json"
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return {}

    @staticmethod
    def _save_segment_index(directory: Path, index: dict[str, Any]) -> None:
        (directory / "segments.json").write_text(json.dumps(index))

    def _keyframes(self, source: Path) -> list[float]:
        key = str(source)
        if key not in self._keyframe_cache:
            self._keyframe_cache[key] = keyframe_times(source)
        return self._keyframe_cache[key]

    @staticmethod
    def _start_offset(video: dict[str, Any]) -> float:
        """FFmpeg's ``-ss`` is offset by the file's start time unless ``-seek_timestamp`` is set."""
        try:
            format_info = json.loads(video["metadata_json"]).get("format", {})
            return float(format_info.get("start_time") or 0.0)
        except (KeyError, TypeError, ValueError):
            return 0.0

    @staticmethod
    def _segment_name(number: int, start: float, end: float) -> str:
        return f"rally_{number:02d}_{start:.2f}-{end:.2f}.mp4"

    @staticmethod
    def _manifest(job: dict[str, Any], video: dict[str, Any], record: dict[str, Any], filename: str,
                  segments: list[dict[str, Any]], duration: float, digest: str | None) -> dict[str, Any]:
        keys = ("index", "review_status", "confidence", "boundary_confidence", "requested_start_ts",
                "requested_end_ts", "exported_start_ts", "exported_end_ts", "file")
        return {
            "generator": {"name": "shuttlestance", "version": __version__, "pipeline_version": PIPELINE_VERSION},
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "job": {"id": job["id"], "attempt": job["attempt"], "config": json.loads(job["config_json"])},
            "video": {
                "id": video["id"], "original_name": video["original_name"], "sha256": video["sha256"],
                "duration": video["duration"], "width": video["width"], "height": video["height"],
                "average_fps": video["average_fps"],
            },
            "export": {
                "id": record["id"], "mode": record["mode"], "quality": record["quality"],
                "filename": filename, "sha256": digest, "duration": duration,
            },
            "rallies": [{key: segment[key] for key in keys} for segment in segments],
            "notes": [
                "Timestamps are presentation timestamps in the preserved original video, in seconds.",
                "Rally boundaries are candidates unless review_status is confirmed or corrected; "
                "confidence values describe activity separation, not rally correctness.",
                "fast quality cuts start at the nearest preceding keyframe, so exported_start_ts may be "
                "earlier than requested_start_ts."
                if record["quality"] == "fast" else
                "accurate quality re-encodes video (libx264 CRF 18) and audio (AAC 160 kbps).",
            ],
        }
