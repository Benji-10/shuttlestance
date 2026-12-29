import json
from pathlib import Path

import numpy as np

from engine import DEFAULT_CONFIG
from engine.pipeline import Pipeline, detect_candidate_rallies


def test_static_uncertain_footage_falls_back_to_whole_video():
    timestamps = np.arange(20) / 6
    result = detect_candidate_rallies(timestamps, np.zeros(20), np.zeros(20), DEFAULT_CONFIG)
    assert len(result) == 1
    assert result[0]["start_ts"] == 0
    assert result[0]["confidence"] <= 0.2
    assert result[0]["evidence"]["fallback"] == "insufficient_activity_separation"


def test_activity_creates_reviewable_candidate_not_ground_truth():
    timestamps = np.arange(30) / 6
    motion = np.where((timestamps > 2) & (timestamps < 5), 0.2, 0.0001)
    speed = np.where((timestamps > 2) & (timestamps < 5), 0.4, 0.001)
    result = detect_candidate_rallies(timestamps, motion, speed, DEFAULT_CONFIG)
    assert len(result) == 1
    assert 1.5 <= result[0]["start_ts"] <= 2.5
    assert "Candidate only" in result[0]["evidence"]["note"]


def test_short_gap_interpolation_and_missing_tail(tmp_path: Path):
    pipeline = object.__new__(Pipeline)
    raw = np.zeros((3, 17, 3), dtype=np.float32)
    raw[:, :, 2] = 0.9
    raw[:, 5, 0] = [0.2, np.nan, 0.4]
    raw[2, 6, :2] = np.nan
    raw[2, 6, 2] = 0.9
    rally = {"id": "test"}
    pipeline._save_pose_checkpoint(
        tmp_path, rally, np.array([0.0, 0.2, 0.4]), np.array([1, 1, 1]),
        np.array([0.8, 0.8, 0.8]), np.zeros((3, 5)), raw,
        {**DEFAULT_CONFIG, "keypoint_confidence": 0.25},
    )
    with np.load(tmp_path / "pose_test.npz") as data:
        assert data["states"][1, 5] == 1
        assert np.isclose(data["keypoints"][1, 5, 0], 0.3)
        assert data["states"][2, 6] == 255
        assert np.isnan(data["keypoints"][2, 6, 0])
        # Raw model values remain available independently of display interpolation.
        assert np.isnan(data["raw_keypoints"][1, 5, 0])


def test_stabilisation_rejects_temporary_off_court_identity_switch():
    # Raw ID 2 jumps to an official at t=0.2; raw ID 5 is the real far player.
    rows = np.array([
        [0.0, 1, .30, .55, .40, .80, .8],
        [0.0, 2, .45, .29, .52, .45, .8],
        [0.2, 1, .31, .56, .41, .81, .8],
        [0.2, 2, .36, .16, .39, .24, .7],  # official
        [0.2, 5, .46, .30, .53, .46, .7],  # actual player
        [0.4, 1, .32, .57, .42, .82, .8],
        [0.4, 2, .47, .31, .54, .47, .8],
    ])
    stable, corrections = Pipeline._stabilise_player_boxes(rows, np.array([0.0, 0.2, 0.4]), [1, 2])
    middle = stable[(stable[:, 0] == 0.2) & (stable[:, 1] == 2)]
    assert len(middle) == 1
    assert middle[0, 2] == .46
    assert corrections >= 1


def test_video_reader_uses_supplied_presentation_timestamps(tmp_path: Path):
    import cv2
    from engine.media import VideoReader
    path = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 24))
    for _ in range(3):
        writer.write(np.zeros((24, 32, 3), dtype=np.uint8))
    writer.release()
    supplied = np.array([0.0, 0.5, 0.75])
    reader = VideoReader(path, supplied)
    timestamps = [timestamp for _, timestamp, _ in reader.read()]
    reader.release()
    assert timestamps == supplied.tolist()
