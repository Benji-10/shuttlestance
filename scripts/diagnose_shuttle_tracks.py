"""Replay the production shuttle tracker on real footage and keep every track, including discarded ones.

The tracker in ``engine/shuttle.py`` only reports flights with at least MIN_HITS detections that move
clear of the players. This script runs the same code unchanged and then inspects the tracker's
internal track list, so short and near-body tracks can be examined. It also marks, for each track,
whether it lies inside the person-box mask, to separate "never detected" from "detected but rejected".

Usage::

    python3 -I scripts/diagnose_shuttle_tracks.py FOOTAGE --job-dir JOB_DIR --out OUT.json \
        [--start 1.4] [--end 14.2] [--set NAME=VALUE ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import shuttle as st  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("footage", type=Path)
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=1e9)
    parser.add_argument("--set", action="append", default=[], help="override a tracker constant, e.g. MIN_HITS=3")
    args = parser.parse_args()
    for assignment in args.set:
        name, value = assignment.split("=", 1)
        setattr(st, name, type(getattr(st, name))(value))
    with np.load(args.job_dir / "lightweight.npz") as data:
        boxes = data["boxes"] if "boxes" in data else data["player_boxes"]
        player_boxes = data["player_boxes"]
        box_times = data["timestamps"]
    capture = cv2.VideoCapture(str(args.footage))
    width, height = int(capture.get(3)), int(capture.get(4))
    frame_rate = capture.get(cv2.CAP_PROP_FPS) or 30.0
    capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(args.start * frame_rate)) - 1))
    tracker = st.ShuttleTracker(width, height, boxes, box_times, frame_rate)
    candidates = 0
    while True:
        index = capture.get(cv2.CAP_PROP_POS_FRAMES)
        ok, frame = capture.read()
        if not ok or index / frame_rate > args.end:
            break
        if index / frame_rate >= args.start - 1e-6:
            candidates += len(tracker.step(frame, index / frame_rate))
    capture.release()
    result = tracker.finish()

    tracks = []
    for track in [*tracker.completed, *tracker.tracks]:
        points = np.asarray(track.points) * np.array([width, height])
        steps = np.hypot(*np.diff(points, axis=0).T) if len(points) > 1 else np.zeros(0)
        clearance = max(tracker.body_distance(t, p) for t, p in zip(track.timestamps, track.points))
        tracks.append({
            "start": round(track.timestamps[0], 4), "end": round(track.timestamps[-1], 4), "hits": len(track.timestamps),
            "from": [round(float(v), 4) for v in track.points[0]], "to": [round(float(v), 4) for v in track.points[-1]],
            "step_px": [round(float(v), 1) for v in steps], "mean_step_px": round(float(steps.mean()), 1) if len(steps) else 0.0,
            "max_clearance": round(clearance, 4), "mean_area": round(float(np.mean(track.areas)), 1),
            "points": [[round(t, 4), round(p[0], 4), round(p[1], 4)] for t, p in zip(track.timestamps, track.points)],
            "kept": len(track.timestamps) >= st.MIN_HITS and clearance >= st.MIN_BODY_CLEARANCE,
        })
    tracks.sort(key=lambda item: item["start"])
    summary = {
        "start": args.start, "end": args.end, "candidate_blobs": candidates, "tracks": len(tracks),
        "kept": sum(track["kept"] for track in tracks), "constants": {
            name: getattr(st, name) for name in (
                "MOTION_THRESHOLD", "BRIGHT_VALUE", "MAX_SATURATION", "MIN_BLOB_AREA", "MAX_BLOB_AREA", "MAX_BLOB_EXTENT",
                "PERSON_MARGIN", "GATE_FRACTION", "MAX_MISSES", "MIN_HITS", "MIN_BODY_CLEARANCE")},
        "accepted": result["flights"], "discarded_short": result["discarded_short"], "discarded_near_body": result["discarded_near_body"],
    }
    args.out.write_text(json.dumps({"summary": summary, "tracks": tracks}))
    print(json.dumps({key: value for key, value in summary.items() if key != "accepted"}))
    print("kept flights:", [(round(f["start_ts"], 2), round(f["end_ts"], 2), f["hits"]) for f in result["flights"]])


if __name__ == "__main__":
    main()
