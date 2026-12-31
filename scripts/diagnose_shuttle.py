"""Frame-level diagnosis of the shuttle detector on real footage (read-only; does not change the tracker).

For every frame in a time range this script records what each stage of the detector in
``engine/shuttle.py`` sees:

* bright moving pixels (grey change > MOTION_THRESHOLD, bright, unsaturated) before any masking;
* connected components of that mask before the person boxes are removed, and whether each one is
  touched by a person box;
* the components the tracker would keep as candidates (size and extent filters);
* small bright blobs found against a static-camera background model instead of the previous frame,
  to show where frame differencing loses the shuttle.

It also writes annotated frames and zoomed contact sheets so the shuttle can be located by eye.

Usage (paths are passed in; the clip is never written to)::

    python3 -I scripts/diagnose_shuttle.py FOOTAGE --job-dir JOB_DIR --out OUT_DIR \
        --start 1.5 --end 14.2 [--sheets 9.0 9.5 10.0] [--crop x y w h] [--zoom 2]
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


def read_frames(path: Path, start: float, end: float, fps: float):
    """Yield (timestamp, frame) for frames in [start, end] plus the frame before start."""
    capture = cv2.VideoCapture(str(path))
    first = max(0, int(round(start * fps)) - 1)
    last = int(round(end * fps))
    capture.set(cv2.CAP_PROP_POS_FRAMES, first)
    for index in range(first, last + 1):
        ok, frame = capture.read()
        if not ok:
            break
        yield index / fps, frame
    capture.release()


def components(mask: np.ndarray):
    count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    return [
        {"x": float(centroids[i][0]), "y": float(centroids[i][1]), "w": int(stats[i][2]), "h": int(stats[i][3]),
         "area": int(stats[i][4]), "left": int(stats[i][0]), "top": int(stats[i][1])}
        for i in range(1, count)
    ]


def passes(blob: dict) -> bool:
    return st.MIN_BLOB_AREA <= blob["area"] <= st.MAX_BLOB_AREA and blob["w"] <= st.MAX_BLOB_EXTENT and blob["h"] <= st.MAX_BLOB_EXTENT


def touched_by_person(blob: dict, mask: np.ndarray) -> bool:
    x1, y1 = blob["left"], blob["top"]
    x2, y2 = x1 + blob["w"], y1 + blob["h"]
    return bool(mask[max(0, y1):y2, max(0, x1):x2].any())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("footage", type=Path)
    parser.add_argument("--job-dir", type=Path, required=True, help="job folder holding lightweight.npz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=1e9)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--sheets", type=float, nargs="*", default=[], help="timestamps for zoomed contact sheets")
    parser.add_argument("--sheet-span", type=float, default=0.2, help="seconds covered by each sheet")
    parser.add_argument("--crop", type=int, nargs=4, default=[360, 220, 560, 420], metavar=("X", "Y", "W", "H"))
    parser.add_argument("--zoom", type=float, default=2.0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with np.load(args.job_dir / "lightweight.npz") as data:
        boxes = data["boxes"] if "boxes" in data else data["player_boxes"]
        box_times = data["timestamps"]
    capture = cv2.VideoCapture(str(args.footage))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    tracker = st.ShuttleTracker(width, height, boxes, box_times, args.fps)

    # Static-camera background: median of frames sampled over the whole clip.
    sample_times = np.arange(0.0, 14.2, 0.25)
    samples = []
    for timestamp, frame in read_frames(args.footage, float(sample_times.min()), float(sample_times.max()) + 0.01, args.fps):
        if any(abs(timestamp - target) < 0.5 / args.fps for target in sample_times):
            samples.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    background = np.median(np.stack(samples), axis=0).astype(np.uint8)
    cv2.imwrite(str(args.out / "background.png"), background)

    records = []
    with (args.out / "frames.jsonl").open("w", encoding="utf-8") as output:
        for timestamp, frame in read_frames(args.footage, args.start, args.end, args.fps):
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            value, saturation = hsv[:, :, 2], hsv[:, :, 1]
            luminance = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            person_mask = tracker.person_mask(timestamp)
            record = {"t": round(timestamp, 4), "person_boxes": int((np.abs(box_times - timestamp) <= st.PERSON_WINDOW).sum())}
            if tracker.previous_gray is not None:
                changed = cv2.absdiff(luminance, tracker.previous_gray) > st.MOTION_THRESHOLD
                bright = (value > st.BRIGHT_VALUE) & (saturation < st.MAX_SATURATION)
                motion = (changed & bright).astype(np.uint8) * 255
                record["bright_pixels"] = int(bright.sum())
                record["bright_changed_pixels"] = int((changed & bright).sum())
                before = components(motion)
                for blob in before:
                    blob["person"] = touched_by_person(blob, person_mask) if person_mask is not None else False
                record["blobs_before_mask"] = before
                masked = motion.copy()
                if person_mask is not None:
                    masked[person_mask > 0] = 0
                closed = cv2.morphologyEx(masked, cv2.MORPH_CLOSE, tracker.kernel)
                after = components(closed)
                for blob in after:
                    blob["candidate"] = passes(blob)
                record["blobs_after_mask"] = after
                record["candidates"] = [blob for blob in after if blob["candidate"]]
                # Background model: bright, unsaturated and different from the static background.
                difference = cv2.absdiff(luminance, background) > st.MOTION_THRESHOLD
                static_motion = (difference & bright).astype(np.uint8) * 255
                if person_mask is not None:
                    static_motion[person_mask > 0] = 0
                static_closed = cv2.morphologyEx(static_motion, cv2.MORPH_CLOSE, tracker.kernel)
                record["background_candidates"] = [blob for blob in components(static_closed) if passes(blob)]
                record["bright_changed_pixels_outside_boxes"] = int(((changed & bright) & (person_mask == 0)).sum()) if person_mask is not None else record["bright_changed_pixels"]
            tracker.previous_gray = luminance
            output.write(json.dumps(record) + "\n")
            records.append(record)
    print(f"frames analysed: {len(records)}")

    # Zoomed contact sheets: every frame of a short span, with the candidates drawn.
    frame_cache = {}
    for sheet_time in args.sheets:
        x, y, w, h = args.crop
        tiles = []
        for timestamp, frame in read_frames(args.footage, sheet_time, sheet_time + args.sheet_span, args.fps):
            record = next((item for item in records if abs(item["t"] - timestamp) < 1e-6), None)
            shown = frame.copy()
            if person_mask is not None and record and record["person_boxes"]:
                near = boxes[np.abs(box_times - timestamp) <= st.PERSON_WINDOW]
                for row in near:
                    x1, y1, x2, y2 = (row[2:6] * np.array([width, height, width, height])).astype(int)
                    cv2.rectangle(shown, (x1 - st.PERSON_MARGIN, y1 - st.PERSON_MARGIN), (x2 + st.PERSON_MARGIN, y2 + st.PERSON_MARGIN), (255, 0, 255), 1)
            if record:
                for blob in record.get("blobs_before_mask", []):
                    colour = (0, 0, 255) if blob["person"] else (255, 200, 0)
                    cv2.rectangle(shown, (blob["left"], blob["top"]), (blob["left"] + blob["w"], blob["top"] + blob["h"]), colour, 1)
                for blob in record.get("candidates", []):
                    cv2.circle(shown, (int(blob["x"]), int(blob["y"])), 9, (0, 255, 0), 1)
            tile = cv2.resize(shown[y:y + h, x:x + w], None, fx=args.zoom, fy=args.zoom, interpolation=cv2.INTER_CUBIC)
            cv2.putText(tile, f"t={timestamp:.3f}s f={round(timestamp * args.fps)}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(tile, f"t={timestamp:.3f}s f={round(timestamp * args.fps)}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            tiles.append(tile)
            frame_cache[timestamp] = frame
        if tiles:
            rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
            cv2.imwrite(str(args.out / f"sheet_{sheet_time:06.2f}.png"), np.vstack(rows))
    print("sheets written:", len(args.sheets))


if __name__ == "__main__":
    main()
