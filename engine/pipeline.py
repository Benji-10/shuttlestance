"""Resumable local badminton tracking, rally candidates and 2D pose estimation."""
from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import DEFAULT_CONFIG, KEYPOINT_NAMES, MODEL_NAME, PIPELINE_VERSION
from .media import VideoReader, extract_frame_timestamps
from .shuttle import ShuttleTracker, shuttle_report

PERSON_MODEL = "yolov8n.pt"
POSE_MODEL = "yolov8n-pose.pt"


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=True), encoding="utf-8")
    temporary.replace(path)


def _hash_model(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iou(first: np.ndarray, second: np.ndarray) -> float:
    left = max(float(first[0]), float(second[0]))
    top = max(float(first[1]), float(second[1]))
    right = min(float(first[2]), float(second[2]))
    bottom = min(float(first[3]), float(second[3]))
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    if intersection <= 0:
        return 0.0
    a_area = max(0.0, float(first[2] - first[0])) * max(0.0, float(first[3] - first[1]))
    b_area = max(0.0, float(second[2] - second[0])) * max(0.0, float(second[3] - second[1]))
    return intersection / (a_area + b_area - intersection + 1e-9)


def detect_candidate_rallies(
    timestamps: np.ndarray,
    motion: np.ndarray,
    player_speed: np.ndarray,
    config: dict[str, Any],
) -> list[dict]:
    """Conservative motion/activity candidates; this is not shuttle/contact detection.

    Uncertain or inseparable signals intentionally fall back to a whole-video candidate.
    """
    duration = float(timestamps[-1] - timestamps[0] + 1.0 / max(config["lightweight_fps"], 1))
    whole = [{
        "start_ts": 0.0, "end_ts": duration,
        "confidence": 0.20, "boundary_confidence": 0.10,
        "evidence": {
            "detector": "motion_activity_v1", "fallback": "insufficient_activity_separation",
            "note": "Review boundaries manually; no shuttle visibility inference is used.",
            "motion_threshold": None, "speed_threshold": None,
        },
    }]
    if len(timestamps) < 8:
        return whole
    motion = np.maximum(np.asarray(motion, dtype=np.float64), 0)
    speed = np.maximum(np.asarray(player_speed, dtype=np.float64), 0)
    motion_threshold = max(0.004, float(np.quantile(motion, 0.10)) * 1.5)
    speed_threshold = max(0.025, float(np.quantile(speed, 0.10)) * 1.5)
    motion_active = motion > motion_threshold
    speed_active = speed > speed_threshold
    active = motion_active | speed_active
    active_fraction = float(np.mean(active))
    if active_fraction < 0.015 or active_fraction > 0.94:
        return whole

    # Require a small amount of temporal support to reject isolated codec/camera noise.
    kernel = np.ones(3, dtype=int)
    support = np.convolve(active.astype(int), kernel, mode="same")
    active = (support >= 2) & active

    intervals: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(active):
        if value and start is None:
            start = index
        elif not value and start is not None:
            intervals.append((start, index - 1))
            start = None
    if start is not None:
        intervals.append((start, len(active) - 1))

    merged: list[list[int]] = []
    for begin, end in intervals:
        if merged and timestamps[begin] - timestamps[merged[-1][1]] <= config["rally_merge_gap"]:
            merged[-1][1] = end
        else:
            merged.append([begin, end])
    min_duration = float(config["rally_min_duration"])
    filtered = [(a, b) for a, b in merged if timestamps[b] - timestamps[a] >= min_duration]
    if not filtered:
        return whole

    result = []
    for begin, end in filtered:
        margins = np.maximum(
            motion[begin:end + 1] / max(motion_threshold, 1e-9),
            speed[begin:end + 1] / max(speed_threshold, 1e-9),
        )
        # Confidence describes activity separation, not rally correctness.
        confidence = float(np.clip(0.35 + 0.12 * np.log1p(np.mean(margins)), 0.2, 0.75))
        result.append({
            "start_ts": float(timestamps[begin]),
            "end_ts": float(timestamps[end]),
            "confidence": round(confidence, 3),
            "boundary_confidence": 0.25,
            "evidence": {
                "detector": "motion_activity_v1",
                "note": "Candidate only. Motion may include non-rally movement; boundaries require review.",
                "motion_threshold": round(motion_threshold, 6),
                "speed_threshold": round(speed_threshold, 6),
                "mean_motion": round(float(np.mean(motion[begin:end + 1])), 6),
                "mean_player_speed": round(float(np.mean(speed[begin:end + 1])), 6),
                "active_sample_fraction": round(float(np.mean(active[begin:end + 1])), 3),
            },
        })
    return result


class Models:
    def __init__(self, config: dict[str, Any], weights_dir: Path):
        self.config = config
        self.weights_dir = weights_dir
        self.person = None
        self.pose = None
        self.device = "cpu"
        self.hashes: dict[str, str] = {}

    def load(self, kind: str):
        from ultralytics import YOLO
        import torch
        requested = self.config.get("device", "auto")
        use_cuda = torch.cuda.is_available() and requested in {"auto", "cuda", "gpu", "0"}
        self.device = "cuda:0" if use_cuda else "cpu"
        filename = PERSON_MODEL if kind == "person" else POSE_MODEL
        weights = self.weights_dir / filename
        weights.parent.mkdir(parents=True, exist_ok=True)
        try:
            model = YOLO(str(weights))
            model.to(self.device)
        except Exception:
            if self.device == "cpu":
                raise
            self.device = "cpu"
            model = YOLO(str(weights))
            model.to("cpu")
        self.hashes[filename] = _hash_model(weights)
        return model

    def record_hashes(self) -> None:
        for filename in [PERSON_MODEL, POSE_MODEL]:
            path = self.weights_dir / filename
            if path.exists():
                self.hashes[filename] = _hash_model(path)

    def get_person(self):
        if self.person is None:
            self.person = self.load("person")
        return self.person

    def get_pose(self):
        if self.pose is None:
            self.pose = self.load("pose")
        return self.pose


class Pipeline:
    def __init__(self, store, data_root: Path):
        self.store = store
        self.data_root = data_root
        self.cancel_events: dict[str, threading.Event] = {}
        self.active_job: str | None = None

    def _job_dir(self, job_id: str) -> Path:
        return self.data_root / "jobs" / job_id

    def _check_cancel(self, job_id: str, checkpoint: Callable[[], None] | None = None) -> None:
        event = self.cancel_events.get(job_id)
        if event is not None and event.is_set():
            if checkpoint:
                checkpoint()
            self.store.update_job(job_id, status="cancelled", message="Processing cancelled")
            raise InterruptedError("Job cancelled")

    def run(self, job_id: str) -> None:
        job = self.store.job(job_id)
        if not job:
            return
        video = self.store.video(job["video_id"])
        if not video:
            self.store.update_job(job_id, status="failed", error="Video metadata is missing")
            return
        config = {**DEFAULT_CONFIG, **json.loads(job["config_json"])}
        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        self.active_job = job_id
        started = time.time()
        self.store.update_job(job_id, status="running", error=None, pipeline_version=PIPELINE_VERSION)
        try:
            timestamps = self._load_or_extract_timestamps(video, job_dir)
            models = Models(config, self.data_root / "models")
            tracks_path = job_dir / "lightweight.npz"
            if not tracks_path.exists():
                self._lightweight(job_id, video, timestamps, job_dir, config, models)
            rallies = self.store.rallies(job_id)
            if not rallies:
                rallies = self._make_rallies(job_id, tracks_path, timestamps, config)
            self.store.update_job(job_id, stage="pose", progress=0.44, message="Preparing pose estimation")
            self._poses(job_id, video, timestamps, rallies, job_dir, config, models)
            if config.get("shuttle_tracking", True):
                self._shuttle(job_id, video, timestamps, rallies, job_dir, config)
            else:
                self.store.execute("UPDATE rallies SET shuttle_status='skipped' WHERE job_id=? AND shuttle_status='pending'", (job_id,))
            summary_path = job_dir / "pose_summary.json"
            summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
            model_names = f"{PERSON_MODEL}+{POSE_MODEL}"
            models.record_hashes()
            hashes = models.hashes
            combined_hash = "|".join(f"{name}:{hashes.get(name, 'pending')}" for name in [PERSON_MODEL, POSE_MODEL])
            self.store.update_job(
                job_id, status="completed", stage="complete", progress=1.0,
                message="Processing complete — review candidate rally boundaries",
                completed_at=time.time(), model_name=model_names,
                model_sha256=combined_hash, device=models.device,
            )
            _atomic_json(job_dir / "run.json", {
                **summary, "elapsed_seconds": round(time.time() - started, 3),
                "pipeline_version": PIPELINE_VERSION, "model_sha256": combined_hash,
                "device": models.device,
            })
        except InterruptedError:
            pass
        except Exception as error:
            import traceback
            traceback.print_exc()
            self.store.update_job(
                job_id, status="failed", error=f"{type(error).__name__}: {error}",
                message="Processing failed — see the error details",
            )
        finally:
            self.active_job = None
            self.cancel_events.pop(job_id, None)

    def _load_or_extract_timestamps(self, video, job_dir: Path) -> np.ndarray:
        shared = self.data_root / "videos" / video["id"] / "frame_timestamps.npy"
        if not shared.exists():
            timestamps = extract_frame_timestamps(self.data_root / video["source_path"])
            temporary = shared.with_name(shared.name + ".tmp.npy")
            np.save(temporary, timestamps)
            temporary.replace(shared)
        return np.load(shared)

    def _lightweight(self, job_id: str, video, timestamps: np.ndarray, job_dir: Path, config, models: Models) -> None:
        self.store.update_job(job_id, stage="tracking", progress=0.06, message="Loading person detector and ByteTrack")
        model = models.get_person()
        fps = float(config["lightweight_fps"])
        targets = np.arange(timestamps[0], timestamps[-1], 1.0 / fps)
        target_index = 0
        previous_gray = None
        previous_tracks: dict[int, tuple[float, float]] = {}
        sample_ts: list[float] = []
        motion_values: list[float] = []
        speed_values: list[float] = []
        box_rows: list[tuple[float, int, float, float, float, float, float]] = []
        reader = VideoReader(self.data_root / video["source_path"], timestamps)
        processed = 0

        def checkpoint(final: bool = False):
            if not sample_ts:
                return
            rows = np.asarray(box_rows, dtype=np.float64).reshape(-1, 7)
            _atomic_npz(
                job_dir / "lightweight.partial.npz",
                timestamps=np.asarray(sample_ts), motion=np.asarray(motion_values),
                player_speed=np.asarray(speed_values),
                boxes=rows[:, [0, 1, 2, 3, 4, 5, 6]],
            )
            if final:
                (job_dir / "lightweight.partial.npz").replace(job_dir / "lightweight.npz")

        try:
            for frame_index, timestamp, frame in reader.read():
                self._check_cancel(job_id)
                if target_index >= len(targets):
                    break
                if timestamp + 1e-6 < targets[target_index]:
                    continue
                target_index += 1
                height, width = frame.shape[:2]
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.GaussianBlur(gray, (5, 5), 0)
                if previous_gray is None:
                    motion = 0.0
                else:
                    delta = cv2.absdiff(gray, previous_gray)
                    motion = float(np.count_nonzero(delta > 22) / delta.size)
                previous_gray = gray

                results = model.track(
                    frame, persist=processed > 0, classes=[0],
                    conf=float(config["person_confidence"]), verbose=False,
                    device=self._model_device(model), max_det=12,
                )
                current_tracks: dict[int, tuple[float, float]] = {}
                frame_boxes: list[list[float]] = []
                if results and results[0].boxes is not None and results[0].boxes.id is not None:
                    tracked = results[0].boxes
                    for index, track_id in enumerate(tracked.id.cpu().numpy()):
                        box = tracked.xyxy.cpu().numpy()[index]
                        identifier = int(track_id)
                        normalized = [box[0] / width, box[1] / height, box[2] / width, box[3] / height]
                        current_tracks[identifier] = (float((box[0] + box[2]) / 2 / width), float((box[1] + box[3]) / 2 / height))
                        confidence = float(tracked.conf.cpu().numpy()[index])
                        frame_boxes.append([identifier, *normalized, confidence])
                speeds: list[float] = []
                for identifier, center in current_tracks.items():
                    if identifier in previous_tracks:
                        old = previous_tracks[identifier]
                        speeds.append(float(np.hypot(center[0] - old[0], center[1] - old[1]) * fps))
                previous_tracks = current_tracks
                speed = max(speeds, default=0.0)
                sample_ts.append(float(timestamp))
                motion_values.append(motion)
                speed_values.append(speed)
                for row in frame_boxes:
                    box_rows.append((timestamp, *row))
                processed += 1
                if processed % 30 == 0:
                    self.store.update_job(
                        job_id, progress=min(0.39, 0.06 + 0.33 * timestamp / max(video["duration"], timestamp)),
                        message=f"Tracking players — {timestamp:.1f}s / {video['duration']:.1f}s",
                    )
                if processed % 120 == 0:
                    checkpoint()
        finally:
            reader.release()
        self._check_cancel(job_id, lambda: checkpoint())
        if not sample_ts:
            raise RuntimeError("No video frames could be decoded")
        checkpoint(final=True)
        rows = np.asarray(box_rows, dtype=np.float64).reshape(-1, 7)
        selected_ids, track_stats = self._select_player_tracks(rows, config)
        # Rally activity must use actual players, not courtside officials or camera operators.
        selected_speed = np.zeros(len(sample_ts), dtype=np.float64)
        selected_rows, identity_corrections = self._stabilise_player_boxes(rows, np.asarray(sample_ts), selected_ids)
        previous_centers: dict[int, tuple[float, float]] = {}
        for index, timestamp in enumerate(sample_ts):
            current: dict[int, tuple[float, float]] = {}
            frame_rows = selected_rows[np.abs(selected_rows[:, 0] - timestamp) < 1e-8] if len(selected_rows) else []
            for row in frame_rows:
                identifier = int(row[1])
                center = (float((row[2] + row[4]) / 2), float((row[3] + row[5]) / 2))
                current[identifier] = center
                if identifier in previous_centers:
                    old = previous_centers[identifier]
                    selected_speed[index] = max(selected_speed[index], float(np.hypot(center[0] - old[0], center[1] - old[1]) * fps))
            previous_centers = current
        _atomic_npz(
            job_dir / "lightweight.npz", timestamps=np.asarray(sample_ts), motion=np.asarray(motion_values),
            player_speed=selected_speed, boxes=rows, player_boxes=selected_rows,
            selected_track_ids=np.asarray(selected_ids, dtype=np.int32),
        )
        _atomic_json(job_dir / "tracking_summary.json", {
            "sample_count": len(sample_ts), "sample_fps": fps,
            "track_ids": sorted(set(int(value) for value in rows[:, 1])),
            "player_track_ids": selected_ids, "track_stats": track_stats,
            "identity_switch_corrections": identity_corrections,
            "detection_count": len(rows), "detector": PERSON_MODEL, "tracker": "ByteTrack",
            "selection": "Dominant tracks by median box area and mean confidence; officials remain in raw detections.",
            "note": "Track IDs are model identities and may switch after occlusion or crossing.",
        })
        self.store.update_job(job_id, stage="rally_detection", progress=0.41, message="Detecting candidate active-play intervals")

    @staticmethod
    def _stabilise_player_boxes(rows: np.ndarray, timestamps: np.ndarray, selected_ids: list[int]) -> tuple[np.ndarray, int]:
        """Assign raw detections to continuous player slots using motion and size evidence."""
        if not len(rows) or not selected_ids:
            return np.empty((0, 7)), 0
        references: dict[int, dict] = {}
        for identifier in selected_ids:
            track = rows[rows[:, 1] == identifier]
            references[identifier] = {
                "area": float(np.median((track[:, 4] - track[:, 2]) * (track[:, 5] - track[:, 3]))),
                "ratio": float(np.median((track[:, 4] - track[:, 2]) / np.maximum(track[:, 5] - track[:, 3], 1e-6))),
            }
        previous: dict[int, np.ndarray] = {}
        velocities: dict[int, np.ndarray] = {identifier: np.zeros(2) for identifier in selected_ids}
        missing: dict[int, int] = {identifier: 0 for identifier in selected_ids}
        output: list[list[float]] = []
        corrections = 0
        for index, timestamp in enumerate(timestamps):
            candidates = rows[np.abs(rows[:, 0] - timestamp) < 1e-8]
            assignment: dict[int, int] = {}
            if len(candidates):
                cost = np.full((len(selected_ids), len(candidates)), 1e6)
                for slot, seed in enumerate(selected_ids):
                    reference_area = references[seed]["area"]
                    previous_box = previous.get(seed)
                    if previous_box is not None:
                        dt = max(timestamp - (timestamps[index - 1] if index else timestamp - 1 / 6), 1 / 30)
                        center = np.array([(previous_box[0] + previous_box[2]) / 2, (previous_box[1] + previous_box[3]) / 2])
                        predicted_center = center + velocities[seed] * min(dt, 0.5)
                        width = max(previous_box[2] - previous_box[0], 1e-4)
                        height = max(previous_box[3] - previous_box[1], 1e-4)
                    else:
                        track = rows[rows[:, 1] == seed]
                        predicted_center = np.array([(track[:, 2] + track[:, 4]) / 2, (track[:, 3] + track[:, 5]) / 2]).mean(axis=1)
                        width = height = max(np.sqrt(reference_area), 1e-4)
                        width = max(width * np.sqrt(max(references[seed]["ratio"], 0.1)), 1e-4)
                        height = max(width / max(references[seed]["ratio"], 0.1), 1e-4)
                    predicted = np.array([
                        predicted_center[0] - width / 2, predicted_center[1] - height / 2,
                        predicted_center[0] + width / 2, predicted_center[1] + height / 2,
                    ])
                    for candidate_index, candidate in enumerate(candidates):
                        box = candidate[2:6]
                        center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
                        distance = float(np.linalg.norm(center - predicted_center))
                        sigma = max(0.065, 0.20 * (timestamps[1] - timestamps[0] if len(timestamps) > 1 else 1 / 6))
                        spatial = float(np.exp(-(distance / sigma) ** 2))
                        area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-8)
                        size_similarity = min(area / reference_area, reference_area / area)
                        seed_bonus = 0.12 if int(candidate[1]) == seed else 0.0
                        score = 0.58 * spatial + 0.30 * size_similarity + seed_bonus
                        # Reject jumps to distant officials/camera operators even if their raw ID matches.
                        if distance > 0.30:
                            score -= 1.0
                        cost[slot, candidate_index] = -score
                slots, candidate_indices = linear_sum_assignment(cost)
                for slot, candidate_index in zip(slots, candidate_indices):
                    if cost[slot, candidate_index] > -0.30:
                        continue
                    seed = selected_ids[slot]
                    assignment[seed] = candidate_index
            for slot, seed in enumerate(selected_ids, start=1):
                candidate_index = assignment.get(seed)
                if candidate_index is None:
                    missing[seed] += 1
                    continue
                candidate = candidates[candidate_index]
                box = candidate[2:6]
                center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
                if seed in previous:
                    dt = max(timestamp - (timestamps[index - 1] if index else timestamp - 1 / 6), 1 / 30)
                    velocity = (center - np.array([(previous[seed][0] + previous[seed][2]) / 2, (previous[seed][1] + previous[seed][3]) / 2])) / dt
                    velocities[seed] = 0.65 * velocities[seed] + 0.35 * np.clip(velocity, -3, 3)
                    if int(candidate[1]) != seed:
                        corrections += 1
                previous[seed] = box
                missing[seed] = 0
                output.append([timestamp, slot, *box, candidate[6]])
        return np.asarray(output, dtype=np.float64).reshape(-1, 7), corrections

    @staticmethod
    def _select_player_tracks(rows: np.ndarray, config: dict) -> tuple[list[int], dict]:
        stats: dict[int, dict] = {}
        for identifier in np.unique(rows[:, 1]).astype(int):
            track_rows = rows[rows[:, 1] == identifier]
            areas = (track_rows[:, 4] - track_rows[:, 2]) * (track_rows[:, 5] - track_rows[:, 3])
            stats[int(identifier)] = {
                "samples": int(len(track_rows)), "median_area": float(np.median(areas)),
                "mean_confidence": float(np.mean(track_rows[:, 6])),
                "first_timestamp": float(track_rows[0, 0]), "last_timestamp": float(track_rows[-1, 0]),
            }
        ranked = sorted(
            stats,
            key=lambda identifier: stats[identifier]["median_area"] * stats[identifier]["mean_confidence"],
            reverse=True,
        )
        selected = ranked[:int(config.get("expected_players", 2))]
        return selected, stats

    @staticmethod
    def _model_device(model) -> str:
        return str(next(model.model.parameters()).device) if hasattr(model, "model") else "cpu"

    def _make_rallies(self, job_id: str, tracks_path: Path, timestamps: np.ndarray, config) -> list[dict]:
        with np.load(tracks_path) as data:
            sample_ts = data["timestamps"]
            motion = data["motion"]
            speed = data["player_speed"]
        candidates = detect_candidate_rallies(sample_ts, motion, speed, config)
        duration = float(timestamps[-1])
        rallies = []
        for index, candidate in enumerate(candidates):
            rallies.append({
                "id": uuid.uuid4().hex, "index": index,
                "start_ts": candidate["start_ts"], "end_ts": candidate["end_ts"],
                "pose_start_ts": max(0.0, candidate["start_ts"] - float(config["pre_rally_buffer"])),
                "pose_end_ts": min(duration, candidate["end_ts"] + float(config["post_rally_buffer"])),
                "confidence": candidate["confidence"],
                "boundary_confidence": candidate["boundary_confidence"],
                "evidence": candidate["evidence"], "pose_status": "pending", "shuttle_status": "pending",
            })
        self.store.set_rallies(job_id, rallies)
        return rallies

    def _poses(self, job_id: str, video, timestamps: np.ndarray, rallies: list[dict], job_dir: Path, config, models: Models) -> None:
        pending = [r for r in rallies if r["pose_status"] != "completed"]
        if not pending:
            return
        self.store.update_job(job_id, stage="pose", progress=0.45, message="Loading 2D pose model")
        pose_model = models.get_pose()
        with np.load(job_dir / "lightweight.npz") as data:
            light_ts = data["timestamps"]
            light_boxes = data["player_boxes"] if "player_boxes" in data else data["boxes"]
            selected_track_ids = [int(value) for value in np.unique(light_boxes[:, 1])] if "player_boxes" in data else ([int(value) for value in data["selected_track_ids"]] if "selected_track_ids" in data else [])
        fps = float(config["pose_fps"])
        pending.sort(key=lambda item: item["pose_start_ts"])
        completed_duration = sum(r["pose_end_ts"] - r["pose_start_ts"] for r in rallies if r["pose_status"] == "completed")
        total_duration = sum(r["pose_end_ts"] - r["pose_start_ts"] for r in rallies) or 1.0
        current = 0
        targets: list[float] = []
        sample_ts: list[float] = []
        sample_players: list[int] = []
        sample_conf: list[float] = []
        sample_kpts: list[np.ndarray] = []
        sample_boxes: list[np.ndarray] = []
        reader = VideoReader(self.data_root / video["source_path"], timestamps)
        last_ts = timestamps[0]
        processed_pose_frames = 0

        def finish_rally():
            nonlocal current, targets, sample_ts, sample_players, sample_conf, sample_kpts, sample_boxes
            if current >= len(pending) or not sample_ts:
                current += 1
                targets = []
                return
            rally = pending[current]
            processed, summary = self._save_pose_checkpoint(
                job_dir, rally, np.asarray(sample_ts), np.asarray(sample_players, dtype=np.int32),
                np.asarray(sample_conf), np.asarray(sample_boxes).reshape(-1, 5),
                np.asarray(sample_kpts), config,
            )
            self.store.execute("UPDATE rallies SET pose_status='completed' WHERE id=?", (rally["id"],))
            processed_duration = completed_duration + sum(
                r["pose_end_ts"] - r["pose_start_ts"] for r in pending[:current + 1]
            )
            self.store.update_job(
                job_id, stage="pose", progress=min(0.85, 0.45 + 0.40 * processed_duration / total_duration),
                message=f"Pose checkpoint saved — candidate {rally['index'] +1}/{len(rallies)} ({processed} frames)",
            )
            current += 1
            targets = []
            sample_ts, sample_players, sample_conf, sample_kpts, sample_boxes = [], [], [], [], []

        try:
            for frame_index, timestamp, frame in reader.read():
                self._check_cancel(job_id)
                while current < len(pending) and timestamp > pending[current]["pose_end_ts"] + 1e-6:
                    finish_rally()
                if current >= len(pending):
                    break
                rally = pending[current]
                if timestamp < rally["pose_start_ts"] - 1e-6:
                    continue
                if not targets:
                    targets = list(np.arange(rally["pose_start_ts"], min(rally["pose_end_ts"] + 1e-6, video["duration"]), 1.0 / fps))
                    targets.append(rally["pose_end_ts"])
                while targets and timestamp > targets[0] + 1.0 / fps:
                    targets.pop(0)
                if not targets or timestamp + 1e-6 < targets[0]:
                    continue
                targets.pop(0)
                height, width = frame.shape[:2]
                results = pose_model.track(
                    frame, persist=processed_pose_frames > 0, classes=[0],
                    conf=float(config["person_confidence"]), verbose=False,
                    device=self._model_device(pose_model), max_det=12,
                )
                global_boxes = light_boxes[np.argmin(np.abs(light_ts - timestamp))] if len(light_ts) else None
                nearest_light = np.argmin(np.abs(light_ts - timestamp)) if len(light_ts) else None
                available_globals: dict[int, np.ndarray] = {}
                if nearest_light is not None and abs(float(light_ts[nearest_light]) - timestamp) <= 0.30:
                    for row in light_boxes:
                        if abs(float(row[0]) - float(light_ts[nearest_light])) < 1e-8:
                            if not selected_track_ids or int(row[1]) in selected_track_ids:
                                available_globals[int(row[1])] = row[2:6].copy()
                if results and results[0].boxes is not None and results[0].keypoints is not None:
                    boxes = results[0].boxes
                    keypoints = results[0].keypoints
                    detections = []
                    for index in range(len(boxes)):
                        kpts = keypoints.data[index].cpu().numpy()
                        conf = keypoints.conf[index].cpu().numpy() if keypoints.conf is not None else np.full(len(kpts), 0.3)
                        normalized_xy = kpts[:, :2].astype(np.float64) / np.asarray([width, height])
                        detections.append((boxes.xyxy[index].cpu().numpy(), np.column_stack([normalized_xy, conf])))
                    assigned_globals: dict[int, int] = {}
                    if available_globals and detections:
                        cost = np.ones((len(detections), len(available_globals)), dtype=np.float64)
                        global_ids = list(available_globals)
                        for d_index, (box, _) in enumerate(detections):
                            for g_index, global_id in enumerate(global_ids):
                                normalized = np.array([
                                    available_globals[global_id][0] * width, available_globals[global_id][1] * height,
                                    available_globals[global_id][2] * width, available_globals[global_id][3] * height,
                                ])
                                cost[d_index, g_index] = 1.0 - _iou(box, normalized)
                        rows, cols = linear_sum_assignment(cost)
                        for d_index, g_index in zip(rows, cols):
                            if cost[d_index, g_index] < 0.90:
                                assigned_globals[d_index] = global_ids[g_index]
                    local_ids = boxes.id.cpu().numpy() if boxes.id is not None else np.arange(len(detections))
                    for index, (box, kpts) in enumerate(detections):
                        player_id = assigned_globals.get(index, 100000 + int(local_ids[index]))
                        if selected_track_ids and player_id >= 100000:
                            continue  # Unmatched off-court detections are not promoted to player identities.
                        sample_ts.append(float(timestamp))
                        sample_players.append(player_id)
                        sample_conf.append(float(boxes.conf[index].cpu()))
                        sample_kpts.append(kpts.astype(np.float32))
                        sample_boxes.append(np.asarray([
                            box[0] / width, box[1] / height, box[2] / width, box[3] / height, float(boxes.conf[index].cpu())
                        ], dtype=np.float32))
                processed_pose_frames += 1
                last_ts = timestamp
            while current < len(pending):
                finish_rally()
        finally:
            reader.release()
        summaries = []
        for rally in rallies:
            path = job_dir / f"pose_{rally['id']}.npz"
            if path.exists():
                with np.load(path) as data:
                    states = data["states"]
                    summaries.append({
                        "rally_index": rally["index"], "frames": int(len(data["timestamps"])),
                        "players": sorted(set(int(x) for x in data["player_ids"])),
                        "measured_fraction": round(float(np.mean((states == 0) | (states == 2))), 4) if states.size else 0,
                        "interpolated_fraction": round(float(np.mean(states == 1)), 4) if states.size else 0,
                        "temporally_filtered_fraction": round(float(np.mean(states == 2)), 4) if states.size else 0,
                        "missing_fraction": round(float(np.mean(states == 255)), 4) if states.size else 0,
                    })
        _atomic_json(job_dir / "pose_summary.json", {
            "rallies": summaries, "keypoints": KEYPOINT_NAMES,
            "coordinate_space": "normalised original decoded frame (x/right, y/down)",
            "note": "Pose is sampled only in buffered candidate intervals; gaps outside them are intentional.",
        })

    def _shuttle(self, job_id: str, video, timestamps: np.ndarray, rallies: list[dict], job_dir: Path, config) -> None:
        """Track shuttle flights at full frame rate inside each buffered rally interval, one checkpoint per rally."""
        # Rallies created moments ago for a first-time job carry the same fields as saved rows.
        pending = [r for r in rallies if r.get("shuttle_status", "pending") == "pending"]
        if not pending:
            return
        if config.get("shuttle_detector", "motion") == "tracknetv3":
            self._shuttle_tracknet(job_id, video, timestamps, pending, job_dir, config)
            return
        self.store.update_job(job_id, stage="shuttle", progress=0.86, message="Tracking the shuttle at full frame rate")
        with np.load(job_dir / "lightweight.npz") as data:
            light_ts = data["timestamps"]
            raw_boxes = data["boxes"] if "boxes" in data else data["player_boxes"]
            player_boxes = data["player_boxes"]
        width, height = int(video["width"]), int(video["height"])
        frame_rate = float(video["average_fps"]) or 30.0
        pending.sort(key=lambda item: item["pose_start_ts"])
        total_duration = sum(r["pose_end_ts"] - r["pose_start_ts"] for r in pending) or 1.0
        done_duration = 0.0
        current = 0
        tracker: ShuttleTracker | None = None
        reader = VideoReader(self.data_root / video["source_path"], timestamps)

        def finish_rally() -> None:
            nonlocal current, tracker, done_duration
            if tracker is None or current >= len(pending):
                current += 1
                tracker = None
                return
            rally = pending[current]
            result = tracker.finish()
            report = shuttle_report(result["flights"], player_boxes, light_ts, frame_rate)
            report.update({
                "rally_id": rally["id"], "index": rally["index"], "detector": "motion",
                "discarded_short": result["discarded_short"], "discarded_near_body": result["discarded_near_body"],
                "frame_rate": frame_rate, "interval": [rally["pose_start_ts"], rally["pose_end_ts"]],
            })
            _atomic_json(job_dir / f"shuttle_{rally['id']}.json", report)
            self.store.execute("UPDATE rallies SET shuttle_status='completed' WHERE id=?", (rally["id"],))
            done_duration += rally["pose_end_ts"] - rally["pose_start_ts"]
            self.store.update_job(
                job_id, stage="shuttle", progress=min(0.96, 0.86 + 0.10 * done_duration / total_duration),
                message=f"Shuttle checkpoint saved — candidate {rally['index'] + 1}/{len(rallies)} "
                        f"({len(report['flights'])} flights, {len(report['contacts'])} contacts)",
            )
            current += 1
            tracker = None

        try:
            for _, timestamp, frame in reader.read():
                self._check_cancel(job_id)
                while current < len(pending) and timestamp > pending[current]["pose_end_ts"] + 1e-6:
                    finish_rally()
                if current >= len(pending):
                    break
                rally = pending[current]
                if timestamp < rally["pose_start_ts"] - 1e-6:
                    continue
                if tracker is None:
                    tracker = ShuttleTracker(width, height, raw_boxes, light_ts, frame_rate)
                tracker.step(frame, float(timestamp))
            while current < len(pending):
                finish_rally()
        finally:
            reader.release()

    def _shuttle_tracknet(self, job_id: str, video, timestamps: np.ndarray, pending: list[dict], job_dir: Path, config) -> None:
        """Track shuttle flights with the learned TrackNetV3 detector (``tracknet.py``), one checkpoint per rally.

        Frames are read once in order and pushed through the detector eight at a time, so memory does not
        grow with the length of a rally. Each rally is processed with a few frames of context on either
        side; positions outside the rally interval are discarded.
        """
        from .tracknet import CONTEXT_FRAMES, TRACKNET_METHOD, TrackNetDetector, ensure_checkpoint, flights_from_positions, median_background

        width, height = int(video["width"]), int(video["height"])
        frame_rate = float(video["average_fps"]) or 30.0
        ensemble = bool(config.get("tracknet_ensemble", False))
        pending = sorted(pending, key=lambda item: item["pose_start_ts"])
        self.store.update_job(job_id, stage="shuttle", progress=0.86,
                              message="Loading the shuttle detector (its weights are downloaded on first use)")
        checkpoint = ensure_checkpoint(self.data_root / "models")
        try:
            import torch
        except ImportError as error:      # the weights are verified above; this is the other thing that can be missing
            raise RuntimeError(
                "PyTorch is required by the TrackNetV3 detector. Install the engine dependencies with "
                "'pip install -r engine/requirements.txt' and run the shuttle pass again."
            ) from error
        requested = config.get("device", "auto")
        device = "cuda:0" if torch.cuda.is_available() and requested in {"auto", "cuda", "gpu", "0"} else "cpu"
        background_path = job_dir / "tracknet_background.npy"
        if background_path.exists():
            background = np.load(background_path)
        else:
            background = median_background(self.data_root / video["source_path"], len(timestamps))
            temporary = job_dir / "tracknet_background.tmp.npy"
            np.save(temporary, background)
            temporary.replace(background_path)
        detector = TrackNetDetector(checkpoint, background, device, ensemble)
        with np.load(job_dir / "lightweight.npz") as data:
            light_ts = data["timestamps"]
            player_boxes = data["player_boxes"]

        windows = []
        for rally in pending:
            first = int(np.searchsorted(timestamps, rally["pose_start_ts"] - 1e-6, side="left"))
            last = int(np.searchsorted(timestamps, rally["pose_end_ts"] + 1e-6, side="right"))
            windows.append((max(0, first - CONTEXT_FRAMES), min(len(timestamps), last + CONTEXT_FRAMES), rally))
        total_duration = sum(r["pose_end_ts"] - r["pose_start_ts"] for _, _, r in windows) or 1.0
        done_duration = 0.0
        current = 0
        records: list[dict] = []

        def finish_rally() -> None:
            nonlocal done_duration, records
            window = windows[current]
            rally = window[2]
            start, end = float(rally["pose_start_ts"]), float(rally["pose_end_ts"])
            positions = sorted((p for p in records + detector.flush() if start - 1e-6 <= p["t"] <= end + 1e-6),
                               key=lambda p: p["t"])            # in time order even when frames were dropped
            result = flights_from_positions(positions, frame_rate, width, height)
            report = shuttle_report(result["flights"], player_boxes, light_ts, frame_rate)
            report.update({
                "rally_id": rally["id"], "index": rally["index"], "detector": "tracknetv3",
                "method": TRACKNET_METHOD, "ensemble": ensemble, "device": device,
                "discarded_short": result["dropped_short"], "discarded_near_body": 0,
                "visible_frames": result["visible_frames"],
                "frame_rate": frame_rate, "interval": [start, end], "positions": positions,
            })
            _atomic_json(job_dir / f"shuttle_{rally['id']}.json", report)
            self.store.execute("UPDATE rallies SET shuttle_status='completed' WHERE id=?", (rally["id"],))
            done_duration += end - start
            self.store.update_job(
                job_id, stage="shuttle", progress=min(0.96, 0.86 + 0.10 * done_duration / total_duration),
                message=f"Shuttle checkpoint saved — candidate {rally['index'] + 1}/{len(pending)} "
                        f"({len(report['flights'])} flights, {len(report['contacts'])} contacts)",
            )
            detector.reset()
            records = []

        reader = VideoReader(self.data_root / video["source_path"], timestamps)
        try:
            for index, timestamp, frame in reader.read():
                self._check_cancel(job_id)
                while current < len(windows) and index >= windows[current][1]:
                    finish_rally()
                    current += 1
                if current >= len(windows):
                    break
                if windows[current][0] <= index:
                    records.extend(detector.push(frame, float(timestamp)))
            while current < len(windows):
                finish_rally()
                current += 1
        finally:
            reader.release()

    def _save_pose_checkpoint(
        self, job_dir: Path, rally: dict, timestamps: np.ndarray, player_ids: np.ndarray,
        confidences: np.ndarray, boxes: np.ndarray, raw: np.ndarray, config: dict,
    ) -> tuple[int, dict]:
        if not len(timestamps):
            arrays = {
                "timestamps": np.empty(0), "player_ids": np.empty(0, dtype=np.int32),
                "detection_conf": np.empty(0), "boxes": np.empty((0, 5)),
                "raw_keypoints": np.empty((0, 17, 3)), "keypoints": np.empty((0, 17, 3)),
                "states": np.empty((0, 17), dtype=np.uint8),
            }
            _atomic_npz(job_dir / f"pose_{rally['id']}.npz", **arrays)
            return 0, {"frames": 0}
        raw = raw.astype(np.float32)
        measured = np.isfinite(raw[:, :, :2]).all(axis=2) & (raw[:, :, 2] >= float(config["keypoint_confidence"]))
        keypoints = raw.copy()
        keypoints[:, :, :2] = np.where(measured[:, :, None], raw[:, :, :2], np.nan)
        states = np.full(measured.shape, 255, dtype=np.uint8)
        states[measured] = 0
        # Interpolate only short, bounded gaps for the same player. Never invent leading/trailing joints.
        for player_id in np.unique(player_ids):
            indices = np.flatnonzero(player_ids == player_id)
            times = timestamps[indices]
            order = np.argsort(times)
            indices = indices[order]
            times = times[order]
            for joint in range(raw.shape[1]):
                valid = np.flatnonzero(measured[indices, joint])
                if valid.size == 0:
                    continue
                for left, right in zip(valid[:-1], valid[1:]):
                    if right <= left + 1:
                        continue
                    if times[right] - times[left] > float(config["max_interpolation_gap"]):
                        continue
                    for position in range(left + 1, right):
                        ratio = (times[position] - times[left]) / (times[right] - times[left])
                        sample_index = indices[position]
                        keypoints[sample_index, joint, :2] = (
                            raw[indices[left], joint, :2] * (1 - ratio) + raw[indices[right], joint, :2] * ratio
                        )
                        states[sample_index, joint] = 1
        # Three-frame temporal median for measured joints only; preserves rapid movement better than averaging.
        for player_id in np.unique(player_ids):
            indices = np.flatnonzero(player_ids == player_id)
            for joint in range(raw.shape[1]):
                for center in range(1, len(indices) - 1):
                    index = indices[center]
                    if states[index, joint] != 0:
                        continue
                    before, after = indices[center - 1], indices[center + 1]
                    if states[before, joint] == 0 and states[after, joint] == 0:
                        values = np.stack([keypoints[before, joint, :2], keypoints[index, joint, :2], keypoints[after, joint, :2]])
                        keypoints[index, joint, :2] = np.median(values, axis=0)
                        if not np.allclose(keypoints[index, joint, :2], raw[index, joint, :2]):
                            states[index, joint] = 2
        _atomic_npz(
            job_dir / f"pose_{rally['id']}.npz", timestamps=timestamps.astype(np.float64),
            player_ids=player_ids.astype(np.int32), detection_conf=confidences.astype(np.float32),
            boxes=boxes.astype(np.float32), raw_keypoints=raw, keypoints=keypoints,
            states=states, keypoint_names=np.asarray(KEYPOINT_NAMES),
        )
        return len(timestamps), {"frames": len(timestamps)}
