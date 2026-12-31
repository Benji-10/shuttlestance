"""TrackNetV3 shuttle detector: network layout, heat map reading, flight splitting, streaming and wiring."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest


def test_network_matches_the_published_layout():
    pytest.importorskip("torch")
    from engine.tracknet import HEIGHT, SEQ_LEN, WIDTH, build_tracknet

    model = build_tracknet()
    state = model.state_dict()
    parameters = sum(value.numel() for value in model.parameters())
    assert parameters == 11_341_000
    assert state["down_block_1.conv_1.conv.weight"].shape == (64, (SEQ_LEN + 1) * 3, 3, 3)
    assert state["predictor.weight"].shape == (SEQ_LEN, 64, 1, 1)
    import torch

    with torch.no_grad():
        output = model(torch.zeros(1, (SEQ_LEN + 1) * 3, HEIGHT, WIDTH))
    assert tuple(output.shape) == (1, SEQ_LEN, HEIGHT, WIDTH)
    assert 0.0 <= float(output.min()) and float(output.max()) <= 1.0


def test_locate_returns_the_centre_of_the_region_around_the_peak():
    from engine.tracknet import HEIGHT, WIDTH, THRESHOLD, locate

    plane = np.zeros((HEIGHT, WIDTH), np.float32)
    assert locate(plane) is None
    plane[50, 100] = 0.9
    plane[50, 101] = 0.7
    plane[51, 100] = 0.6
    x, y, peak = locate(plane)
    assert 99.5 <= x <= 100.5 and 49.5 <= y <= 50.5 and abs(peak - 0.9) < 1e-6
    plane[200, 400] = 0.99                       # a hotter, separate region becomes the measured one
    assert locate(plane) == (400.0, 200.0, pytest.approx(0.99))
    plane[200, 400] = THRESHOLD - 0.01
    assert locate(plane)[2] == pytest.approx(0.9)


def _position(index: float, x: float, y: float, visible: bool = True) -> dict:
    return {"t": round(index / 30.0, 4), "x": x if visible else None, "y": y if visible else None,
            "confidence": 0.9 if visible else 0.1, "visible": visible}


def test_flights_split_at_gaps_and_contacts_and_drop_short_blips():
    from engine.tracknet import MAX_GAP_FRAMES, flights_from_positions

    frames = []
    # Flight 1: eight visible frames, two missing, then more visible frames along the same line.
    for index in range(20):
        if index in (9, 10):
            frames.append(_position(index, 0, 0, visible=False))
        else:
            frames.append(_position(index, 0.2 + 0.01 * index, 0.3))
    # A contact: the shuttle reverses direction sharply.
    for index in range(20, 30):
        frames.append(_position(index, 0.4 - 0.01 * (index - 20), 0.3))
    # A gap longer than the limit, then a flight of three frames (the minimum).
    index = 30 + MAX_GAP_FRAMES + 1
    for offset in range(3):
        frames.append(_position(index + offset, 0.6 + 0.02 * offset, 0.5))
    # A two-frame blip far away is not a flight.
    index += 3
    frames.extend([_position(index, 0.9, 0.9), _position(index + 1, 0.9, 0.9)])

    result = flights_from_positions(frames, 30.0, 1280, 720)
    assert result["dropped_short"] == 1
    assert result["visible_frames"] == 33
    assert len(result["flights"]) == 3
    first, second, third = result["flights"]
    # The frame at which the direction turns is the last frame of the incoming flight.
    assert len(first["points"]) == 21 and first["hits"] == 19
    assert first["point_states"] == [0] * 9 + [1, 1] + [0] * 10
    # Missing frames lie on the straight line between their neighbours, in proportion to their frame distance.
    assert first["points"][9][1] == pytest.approx(first["points"][8][1] + (first["points"][11][1] - first["points"][8][1]) / 3, abs=1e-4)
    assert first["points"][10][1] == pytest.approx(first["points"][8][1] + 2 * (first["points"][11][1] - first["points"][8][1]) / 3, abs=1e-4)
    assert first["start"][0] == pytest.approx(0.2) and first["end"][0] == pytest.approx(0.4)
    assert first["duration_s"] == pytest.approx(0.667, abs=1e-3)
    assert second["start"][0] == pytest.approx(0.39) and second["hits"] == 9
    assert first["end_ts"] < second["start_ts"] and second["end_ts"] < third["start_ts"]
    assert third["hits"] == 3 and third["path_px"] == pytest.approx(2 * 0.02 * 1280, abs=0.1)


class _StubDetector:
    """Stands in for TrackNetDetector: records leave one at a time from ``push``; ``flush`` returns the last three."""

    def __init__(self, checkpoint, background, device="cpu", ensemble=False):
        self.calls = []
        self.pushed = []
        self.held = []

    @staticmethod
    def _record(index, timestamp):
        return {"t": round(timestamp, 4), "x": 0.3 + 0.01 * index, "y": 0.4, "confidence": 0.9, "visible": True}

    def push(self, frame, timestamp):
        self.pushed.append(timestamp)
        record = self._record(len(self.pushed) - 1, timestamp)
        if len(self.pushed) % 4 == 0:
            self.held.append(record)           # some records only leave with flush
            return []
        return [record]

    def flush(self):
        positions, self.held = self.held, []
        self.calls.append(list(self.pushed))
        self.pushed = []
        return positions

    def reset(self):
        self.pushed = []
        self.held = []


def _video(tmp_path: Path, frames: int = 40) -> tuple["Store", Path, np.ndarray]:
    from engine.store import Store

    store = Store(tmp_path)
    store.execute(
        """INSERT INTO videos(id,original_name,source_path,sha256,duration,width,height,codec,
           pixel_format,average_fps,r_frame_rate,metadata_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("v1", "clip.mp4", "videos/v1/original.mp4", "abc", frames / 30, 320, 180, "h264", "yuv420p", 30, "30/1", "{}", 1),
    )
    store.execute(
        """INSERT INTO jobs(id,video_id,status,stage,progress,message,config_json,created_at,updated_at)
           VALUES('j1','v1','running','shuttle',0.85,'shuttle','{}',1,1)"""
    )
    (tmp_path / "videos" / "v1").mkdir(parents=True)
    writer = cv2.VideoWriter(str(tmp_path / "videos" / "v1" / "original.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 180))
    for _ in range(frames):
        writer.write(np.full((180, 320, 3), 90, np.uint8))
    writer.release()
    job_dir = tmp_path / "jobs" / "j1"
    job_dir.mkdir(parents=True)
    light_times = np.arange(0, frames / 30, 1 / 6)
    np.savez_compressed(
        job_dir / "lightweight.npz", boxes=np.zeros((0, 7)), player_boxes=np.zeros((0, 7)), timestamps=light_times,
        motion=np.zeros(len(light_times)), player_speed=np.zeros(len(light_times)),
    )
    return store, job_dir, np.arange(frames) / 30


RALLY = {
    "id": "r1", "index": 0, "start_ts": 0.55, "end_ts": 0.75, "pose_start_ts": 0.5, "pose_end_ts": 0.8,
    "confidence": .5, "boundary_confidence": .25, "evidence": {}, "pose_status": "completed", "shuttle_status": "pending",
}


def test_pipeline_tracks_with_tracknet_when_configured(tmp_path: Path, monkeypatch):
    pytest.importorskip("torch")
    from engine import DEFAULT_CONFIG
    import engine.tracknet as tracknet
    from engine.pipeline import Pipeline

    store, job_dir, timestamps = _video(tmp_path)
    store.set_rallies("j1", [dict(RALLY)])
    saved = {}
    monkeypatch.setattr(tracknet, "ensure_checkpoint", lambda models_dir: saved.setdefault("models_dir", models_dir))
    monkeypatch.setattr(tracknet, "median_background", lambda path, count: np.zeros((180, 320, 3), np.uint8))
    detector = _StubDetector(None, None)
    monkeypatch.setattr(tracknet, "TrackNetDetector", lambda *args, **kwargs: detector)
    pipeline = object.__new__(Pipeline)
    pipeline.store = store
    pipeline.data_root = tmp_path
    pipeline.cancel_events = {}
    config = {**DEFAULT_CONFIG, "shuttle_detector": "tracknetv3"}
    video = {"id": "v1", "width": 320, "height": 180, "average_fps": 30.0, "source_path": "videos/v1/original.mp4"}
    pipeline._shuttle("j1", video, timestamps, store.rallies("j1"), job_dir, config)

    assert saved["models_dir"] == tmp_path / "models"
    assert len(detector.calls) == 1
    pushed = detector.calls[0]
    # Eight context frames on both sides of the interval, with the video's presentation timestamps.
    assert len(pushed) == 26 and pushed[0] == pytest.approx(0.5 - 8 / 30) and pushed[-1] == pytest.approx(0.8 + 8 / 30)
    report = json.loads((job_dir / "shuttle_r1.json").read_text())
    assert report["detector"] == "tracknetv3" and report["method"] == tracknet.TRACKNET_METHOD
    assert report["ensemble"] is False and report["device"] == "cpu"
    assert [round(p["t"], 4) for p in report["positions"]] == [round(t, 4) for t in pushed if 0.5 - 1e-6 <= t <= 0.8 + 1e-6]
    assert len(report["positions"]) == 10
    assert len(report["flights"]) == 1 and report["flights"][0]["shape"] == "flat and fast"
    assert report["flights"][0]["hits"] == 10
    assert report["discarded_near_body"] == 0 and report["visible_frames"] == 10
    assert (job_dir / "tracknet_background.npy").exists()
    assert [rally["shuttle_status"] for rally in store.rallies("j1")] == ["completed"]
    job = store.job("j1")
    assert job["stage"] == "shuttle" and 0.95 <= job["progress"] <= 0.96
    store.close()


def test_missing_tracknet_weights_fail_the_pass_with_instructions(tmp_path: Path, monkeypatch):
    from engine import DEFAULT_CONFIG
    import engine.tracknet as tracknet
    from engine.pipeline import Pipeline

    store, job_dir, timestamps = _video(tmp_path)
    store.set_rallies("j1", [dict(RALLY)])

    def missing(models_dir):
        raise RuntimeError("TrackNetV3 weights are not installed.")

    monkeypatch.setattr(tracknet, "ensure_checkpoint", missing)
    pipeline = object.__new__(Pipeline)
    pipeline.store = store
    pipeline.data_root = tmp_path
    pipeline.cancel_events = {}
    video = {"id": "v1", "width": 320, "height": 180, "average_fps": 30.0, "source_path": "videos/v1/original.mp4"}
    with pytest.raises(RuntimeError, match="not installed"):
        pipeline._shuttle("j1", video, timestamps, store.rallies("j1"), job_dir, {**DEFAULT_CONFIG, "shuttle_detector": "tracknetv3"})
    # Nothing was marked as tracked, so the pass can be repeated once the weights are in place.
    assert [rally["shuttle_status"] for rally in store.rallies("j1")] == ["pending"]
    assert not (job_dir / "shuttle_r1.json").exists()
    store.close()


def test_detector_streams_frames_with_the_batch_indexing(tmp_path: Path, monkeypatch):
    """Every frame gets the heat map of its own window position, in both window modes."""
    from engine.tracknet import HEIGHT, SEQ_LEN, WIDTH, TrackNetDetector

    detector = object.__new__(TrackNetDetector)
    detector.ensemble = False
    detector.weights = np.arange(1, SEQ_LEN + 1, dtype=np.float64)
    detector.reset()
    seen = []

    def heat(self, frames):
        # Each frame carries its index in its top-left pixel; the blob sits at x = index * 10 + 5.
        indices = [int(frame[0, 0, 0]) for frame in frames]
        seen.append(indices)
        planes = np.zeros((SEQ_LEN, HEIGHT, WIDTH), np.float32)
        for channel, index in enumerate(indices):
            planes[channel, 100, index * 10 + 5] = 0.8
        return planes

    monkeypatch.setattr(TrackNetDetector, "_heat", heat)
    for count in (SEQ_LEN, 2 * SEQ_LEN, 2 * SEQ_LEN + 3, 5):
        for ensemble in (False, True):
            detector.ensemble = ensemble
            frames = [np.full((32, 32, 3), index, np.uint8) for index in range(count)]
            records = detector.detect(frames, [index / 30 for index in range(count)])
            assert [round(record["x"] * WIDTH) for record in records] == [index * 10 + 5 for index in range(count)]
            assert all(record["visible"] and record["confidence"] == pytest.approx(0.8) for record in records)
            assert [round(record["t"], 4) for record in records] == [round(index / 30, 4) for index in range(count)]
    # Non-overlapping windows: eight frames each, a partial final window padded by repeating its final frame.
    assert list(range(8)) in seen and list(range(8, 16)) in seen
    assert [16, 17, 18, 18, 18, 18, 18, 18] in seen and [0, 1, 2, 3, 4, 4, 4, 4] in seen
    assert detector.detect([], []) == []


def test_detector_handles_a_sequence_that_is_not_pushed_after_reset():
    from engine.tracknet import TrackNetDetector

    detector = object.__new__(TrackNetDetector)
    detector.ensemble = True
    detector.reset()
    assert detector.flush() == []


def test_shuttle_api_records_the_detector_choice(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("SHUTTLESTANCE_DATA_DIR", str(tmp_path))
    from fastapi.testclient import TestClient
    from pydantic import ValidationError
    from engine.main import ProcessConfig, create_app
    from engine.store import Store

    store, _, _ = _video(tmp_path)
    store.execute("UPDATE jobs SET status='completed', stage='complete', progress=1 WHERE id='j1'")
    store.set_rallies("j1", [{
        "id": "r1", "index": 0, "start_ts": 0.3, "end_ts": 1.0, "pose_start_ts": 0.2, "pose_end_ts": 1.1,
        "confidence": .5, "boundary_confidence": .25, "evidence": {}, "pose_status": "completed",
        "shuttle_status": "completed",
    }])
    store.close()
    app = create_app()
    client = TestClient(app)
    token = (tmp_path / ".local" / "engine-token").read_text()
    headers = {"Authorization": f"Bearer {token}"}

    report = client.get("/api/jobs/j1/shuttle", headers=headers).json()["rallies"][0]
    assert report["detector"] == "motion" and report["positions"] == [] and report["status"] == "completed"

    assert client.post("/api/jobs/j1/shuttle", json={"detector": "yolo"}, headers=headers).status_code == 422
    response = client.post("/api/jobs/j1/shuttle", json={"detector": "tracknetv3", "ensemble": True}, headers=headers)
    assert response.status_code == 202 and response.json()["job"]["status"] == "queued"
    store = Store(tmp_path)
    assert json.loads(store.job("j1")["config_json"]) == {"shuttle_detector": "tracknetv3", "tracknet_ensemble": True}
    assert [rally["shuttle_status"] for rally in store.rallies("j1")] == ["pending"]
    store.close()
    # A request without a body keeps the stored settings.
    store = Store(tmp_path)
    store.execute("UPDATE jobs SET status='completed' WHERE id='j1'")
    store.close()
    assert client.post("/api/jobs/j1/shuttle", headers=headers).status_code == 202
    store = Store(tmp_path)
    assert json.loads(store.job("j1")["config_json"])["shuttle_detector"] == "tracknetv3"
    store.close()
    with pytest.raises(ValidationError):
        ProcessConfig(shuttle_detector="yolo")
    assert ProcessConfig().shuttle_detector == "motion" and ProcessConfig().tracknet_ensemble is False
