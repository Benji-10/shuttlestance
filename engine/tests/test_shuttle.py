"""Shuttle flight tracking and contact inference."""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

WIDTH, HEIGHT, FPS = 640, 360, 30.0


def background() -> np.ndarray:
    frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    frame[:] = (70, 120, 70)                       # dark green court
    cv2.line(frame, (0, 180), (WIDTH, 180), (240, 240, 240), 2)   # a static white line
    return frame


def person_boxes(times, box, player_id=1):
    return np.array([[t, player_id, *box, 0.9] for t in times], dtype=np.float64)


def draw_blob(frame, x, y, radius=3):
    cv2.circle(frame, (int(round(x)), int(round(y))), radius, (255, 255, 255), -1)


def test_tracker_follows_a_synthetic_flight():
    from engine.shuttle import ShuttleTracker, flight_shape
    boxes = person_boxes(np.arange(0, 1.5, 1 / 6), [0.0, 0.8, 0.12, 1.0])
    tracker = ShuttleTracker(WIDTH, HEIGHT, boxes, boxes[:, 0], FPS)
    path = []
    for index in range(41):
        x = 100 + 11 * index
        y = 60 + 0.6 * (index - 20) ** 2
        path.append((x, y))
        frame = background()
        draw_blob(frame, x, y)
        tracker.step(frame, index / FPS)
    result = tracker.finish()
    assert len(result["flights"]) == 1
    flight = result["flights"][0]
    assert flight["hits"] >= 38
    assert flight["coverage"] > 0.9
    apex_x, apex_y = flight["apex"]
    assert apex_x * WIDTH == pytest.approx(320, abs=12)
    assert apex_y * HEIGHT == pytest.approx(60, abs=2)
    assert flight["smoothness_px"] < 2.0
    assert flight_shape(flight) == "high arc"
    # The first frame has no previous frame to compare with, so the flight starts at the second blob position.
    assert [round(p[1] * WIDTH) for p in flight["points"][:3]] == pytest.approx([111, 122, 133], abs=1)


def test_motion_that_stays_next_to_a_player_is_not_a_flight():
    from engine.shuttle import ShuttleTracker
    boxes = person_boxes(np.arange(0, 1.5, 1 / 6), [0.4, 0.5, 0.6, 0.9])
    tracker = ShuttleTracker(WIDTH, HEIGHT, boxes, boxes[:, 0], FPS)
    for index in range(30):
        frame = background()
        draw_blob(frame, 0.62 * WIDTH + 4 * (index % 6), 0.52 * HEIGHT)   # racket-like motion just outside the box
        tracker.step(frame, index / FPS)
    result = tracker.finish()
    assert result["flights"] == [] and result["discarded_near_body"] >= 1


def test_contacts_alternate_after_the_first_contact_of_a_chain():
    """Body boxes cannot separate two players who overlap at the net, so singles alternation takes over."""
    from engine.shuttle import contact_events
    boxes = person_boxes(np.arange(0, 5.0, 1 / 6), [0.35, 0.5, 0.55, 0.9], 1)      # near player, reaching up to the net
    boxes = np.vstack([boxes, person_boxes(np.arange(0, 5.0, 1 / 6), [0.36, 0.25, 0.85, 0.52], 2)])  # far player behind
    flights = [
        {"start_ts": 0.2, "end_ts": 1.0, "start": [0.1, 0.1], "end": [0.80, 0.40], "apex": [0.45, 0.05], "duration_s": 0.8},
        {"start_ts": 1.03, "end_ts": 1.6, "start": [0.79, 0.41], "end": [0.45, 0.49], "apex": [0.6, 0.3], "duration_s": 0.57},
        {"start_ts": 1.63, "end_ts": 2.2, "start": [0.46, 0.50], "end": [0.90, 0.60], "apex": [0.7, 0.2], "duration_s": 0.57},
        {"start_ts": 3.5, "end_ts": 4.0, "start": [0.88, 0.59], "end": [0.50, 0.75], "apex": [0.88, 0.59], "duration_s": 0.5},
        {"start_ts": 4.03, "end_ts": 4.6, "start": [0.52, 0.74], "end": [0.1, 0.2], "apex": [0.3, 0.1], "duration_s": 0.57},
    ]
    # The far player's box is nearer to the second contact too; alternation still gives it to the near player.
    # The 1.3 s gap before the fourth flight breaks the chain: no contact is inferred for it, and the
    # contact after it is seeded by position again.
    events = contact_events(flights, boxes, boxes[:, 0])
    assert [(event["player_id"], event["basis"]) for event in events] == [(2, "position"), (1, "alternation"), (1, "position")]


def test_contacts_by_position_and_alternation():
    from engine.shuttle import contact_events
    boxes = person_boxes(np.arange(0, 3.0, 1 / 6), [0.35, 0.5, 0.5, 0.9], 1)
    boxes = np.vstack([boxes, person_boxes(np.arange(0, 3.0, 1 / 6), [0.7, 0.2, 0.85, 0.6], 2)])
    flights = [
        {"start_ts": 0.2, "end_ts": 1.0, "start": [0.1, 0.1], "end": [0.40, 0.50], "apex": [0.25, 0.05], "duration_s": 0.8},
        {"start_ts": 1.2, "end_ts": 1.9, "start": [0.42, 0.48], "end": [0.78, 0.62], "apex": [0.6, 0.3], "duration_s": 0.7},
        {"start_ts": 2.2, "end_ts": 2.6, "start": [0.2, 0.3], "end": [0.3, 0.6], "apex": [0.2, 0.3], "duration_s": 0.4},
        {"start_ts": 4.0, "end_ts": 4.4, "start": [0.5, 0.4], "end": [0.5, 0.6], "apex": [0.5, 0.4], "duration_s": 0.4},
    ]
    events = contact_events(flights, boxes, boxes[:, 0])
    assert [event["basis"] for event in events] == ["position", "alternation"]
    assert events[0]["player_id"] == 1 and events[0]["ts"] == pytest.approx(1.1)
    assert events[1]["player_id"] == 2 and events[1]["ts"] == pytest.approx(2.05)
    assert events[1]["outgoing_shape"] == "descending"
    # A gap longer than the contact window breaks the chain: no contact is inferred before the last flight.
    assert all(event["ts"] < 3.0 for event in events)


def test_shuttle_api_reports_checkpoints_and_queues_tracking(tmp_path: Path):
    from fastapi.testclient import TestClient
    from engine.main import create_app
    from engine.store import Store
    os.environ["SHUTTLESTANCE_DATA_DIR"] = str(tmp_path)
    store = Store(tmp_path)
    store.execute(
        """INSERT INTO videos(id,original_name,source_path,sha256,duration,width,height,codec,
           pixel_format,average_fps,r_frame_rate,metadata_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("v1", "match.mp4", "videos/v1/original.mp4", "abc", 10.0, 640, 480, "h264", "yuv420p", 30, "30/1", "{}", 1),
    )
    store.execute(
        """INSERT INTO jobs(id,video_id,status,stage,progress,message,config_json,created_at,updated_at)
           VALUES('j1','v1','completed','complete',1,'done','{}',1,1)"""
    )
    store.set_rallies("j1", [
        {"id": "r1", "index": 0, "start_ts": 0, "end_ts": 2, "pose_start_ts": 0, "pose_end_ts": 2,
         "confidence": .5, "boundary_confidence": .25, "evidence": {}, "pose_status": "completed", "shuttle_status": "completed"},
        {"id": "r2", "index": 1, "start_ts": 3, "end_ts": 5, "pose_start_ts": 3, "pose_end_ts": 5,
         "confidence": .5, "boundary_confidence": .25, "evidence": {}, "pose_status": "completed"},
    ])
    job_dir = tmp_path / "jobs" / "j1"
    job_dir.mkdir(parents=True)
    np.savez_compressed(job_dir / "lightweight.npz", boxes=np.zeros((0, 7)), timestamps=np.zeros(0), player_boxes=np.zeros((0, 7)))
    (job_dir / "shuttle_r1.json").write_text(json.dumps({
        "rally_id": "r1", "index": 0, "flights": [{"start_ts": 0.5, "end_ts": 1.0, "points": [[0.5, 0.1, 0.1]]}],
        "contacts": [{"ts": 1.1, "player_id": 1, "basis": "position"}], "method": "synthetic",
    }))
    store.close()
    app = create_app()
    client = TestClient(app)
    token = (tmp_path / ".local" / "engine-token").read_text()
    headers = {"Authorization": f"Bearer {token}"}

    report = client.get("/api/jobs/j1/shuttle", headers=headers).json()
    assert [rally["status"] for rally in report["rallies"]] == ["completed", "pending"]
    assert report["rallies"][0]["flights"][0]["end_ts"] == 1.0
    assert report["rallies"][1]["flights"] == [] and report["method"]

    queued = client.post("/api/jobs/j1/shuttle", headers=headers)
    assert queued.status_code == 202 and queued.json()["job"]["status"] == "queued"
    assert client.post("/api/jobs/j1/shuttle", headers=headers).status_code == 409   # already queued
    store = Store(tmp_path)
    assert [rally["shuttle_status"] for rally in store.rallies("j1")] == ["pending", "pending"]
    store.close()


def test_first_time_job_runs_the_shuttle_pass_on_freshly_created_rallies(tmp_path: Path):
    """A new video's rallies exist only in memory when the shuttle pass first runs (no saved rows yet)."""
    from engine import DEFAULT_CONFIG
    from engine.pipeline import Pipeline
    from engine.store import Store
    store = Store(tmp_path)
    store.execute(
        """INSERT INTO videos(id,original_name,source_path,sha256,duration,width,height,codec,
           pixel_format,average_fps,r_frame_rate,metadata_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("v1", "clip.mp4", "videos/v1/original.mp4", "abc", 0.67, 320, 180, "h264", "yuv420p", 30, "30/1", "{}", 1),
    )
    store.execute(
        """INSERT INTO jobs(id,video_id,status,stage,progress,message,config_json,created_at,updated_at)
           VALUES('j1','v1','running','pose',0.85,'pose','{}',1,1)"""
    )
    (tmp_path / "videos" / "v1").mkdir(parents=True)
    timestamps = np.arange(20) / 30
    writer = cv2.VideoWriter(str(tmp_path / "videos" / "v1" / "original.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 180))
    for index in range(20):
        frame = np.zeros((180, 320, 3), np.uint8)
        frame[:] = (70, 120, 70)
        cv2.circle(frame, (40 + 12 * index, 50), 3, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    job_dir = tmp_path / "jobs" / "j1"
    job_dir.mkdir(parents=True)
    light_times = np.arange(0, 0.67, 1 / 6)
    np.savez_compressed(
        job_dir / "lightweight.npz", boxes=np.zeros((0, 7)), player_boxes=np.zeros((0, 7)), timestamps=light_times,
        motion=np.zeros(len(light_times)), player_speed=np.zeros(len(light_times)),
    )
    pipeline = object.__new__(Pipeline)
    pipeline.store = store
    pipeline.data_root = tmp_path
    pipeline.cancel_events = {}
    rallies = pipeline._make_rallies("j1", job_dir / "lightweight.npz", timestamps, DEFAULT_CONFIG)
    assert rallies and all(rally["shuttle_status"] == "pending" for rally in rallies)
    pipeline._shuttle("j1", {"id": "v1", "width": 320, "height": 180, "average_fps": 30.0, "source_path": "videos/v1/original.mp4"},
                      timestamps, rallies, job_dir, DEFAULT_CONFIG)
    report = json.loads((job_dir / f"shuttle_{rallies[0]['id']}.json").read_text())
    assert len(report["flights"]) == 1 and report["index"] == 0
    assert [rally["shuttle_status"] for rally in store.rallies("j1")] == ["completed"]
    store.close()
