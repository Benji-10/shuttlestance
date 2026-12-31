"""Local badminton video and pose processing engine."""

__version__ = "0.1.0"
PIPELINE_VERSION = "1.0.0"
MODEL_NAME = "yolov8n-pose.pt"
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
SKELETON_EDGES = [
    [5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12],
    [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
]
DEFAULT_CONFIG = {
    "lightweight_fps": 6.0,
    "pose_fps": 12.0,
    "person_confidence": 0.30,
    "keypoint_confidence": 0.25,
    "pre_rally_buffer": 1.0,
    "post_rally_buffer": 1.0,
    "max_interpolation_gap": 0.40,
    "rally_min_duration": 1.20,
    "rally_merge_gap": 1.00,
    "device": "auto",
    "expected_players": 2,
    "shuttle_tracking": True,
    "shuttle_detector": "motion",      # "motion" (shuttle.py) or "tracknetv3" (tracknet.py, downloads weights on first use)
    "tracknet_ensemble": False,        # TrackNetV3: average overlapping windows (about eight times slower)
}
