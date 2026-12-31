"""Score shuttle tracker output against a reference trajectory (for diagnosis only).

Coverage is the share of reference frames in which the tracker reports a flight point within ``--radius``
pixels of the reference position. Off-reference points are tracker flight points that lie further than
``--radius`` from the reference in a frame where the reference is confident; they are a proxy for false
detections (a point can only be counted when the reference itself has a position in that frame).

Usage::

    python3 -I scripts/evaluate_shuttle_tracker.py --reference TRACKNET_RESULT.json --tracks TRACKS.json [...]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True, help="output of run_tracknetv3.py")
    parser.add_argument("--tracks", type=Path, required=True, help="output of diagnose_shuttle_tracks.py")
    parser.add_argument("--radius", type=float, default=12.0)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=1e9)
    args = parser.parse_args()
    reference = {item["frame"]: item for item in json.loads(args.reference.read_text())["frames"]}
    tracks = json.loads(args.tracks.read_text())["tracks"]
    kept = [track for track in tracks if track["kept"]]
    points: dict[int, list] = {}
    for track in kept:
        for t, x, y in track["points"]:
            points.setdefault(round(t * 30), []).append((x * 1280, y * 720))
    covered = reference_frames = off = kept_points = 0
    for frame, item in reference.items():
        t = frame / 30
        if not args.start <= t <= args.end or not item.get("strong"):
            continue
        reference_frames += 1
        x, y = item["strong_x"], item["strong_y"]
        near = [point for point in points.get(frame, []) if math.hypot(point[0] - x, point[1] - y) <= args.radius]
        covered += bool(near)
        off += len(points.get(frame, [])) - len(near)
    for frame, item in points.items():
        kept_points += len(item)
    tracked_seconds = sum(track["end"] - track["start"] for track in kept)
    print(json.dumps({
        "tracks": args.tracks.name, "kept_flights": len(kept), "kept_points": kept_points,
        "tracked_seconds": round(tracked_seconds, 2), "reference_frames": reference_frames,
        "coverage": round(covered / reference_frames, 3) if reference_frames else None,
        "off_reference_points": off,
    }))


if __name__ == "__main__":
    main()
