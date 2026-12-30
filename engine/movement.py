"""Player movement in court metres, derived from tracking boxes and a court calibration.

The player's ground position is approximated by the bottom-centre of their
tracking box (between the feet for an upright player). Positions are smoothed
with a short centred window, steps below a few centimetres are treated as
detector jitter, and gaps longer than the tracking sample interval break the
path so unobserved movement is never invented.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .court import COURT_WIDTH, HALF, project_to_court, zone_of

SMOOTHING_WINDOW = 3
GAP_FACTOR = 1.6
MIN_STEP_M = 0.03
PEAK_WINDOW = 3


def foot_points(player_boxes: np.ndarray, player_id: int) -> tuple[np.ndarray, np.ndarray]:
    rows = player_boxes[player_boxes[:, 1] == player_id]
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    timestamps = rows[:, 0]
    feet = np.column_stack(((rows[:, 2] + rows[:, 4]) / 2.0, rows[:, 5]))
    return timestamps, feet


def continuous_runs(timestamps: np.ndarray) -> list[slice]:
    """Slices of consecutive samples with no tracking gap between them."""
    if len(timestamps) < 2:
        return [slice(0, len(timestamps))]
    deltas = np.diff(timestamps)
    expected = float(np.median(deltas))
    breaks = [0] + [int(i) + 1 for i, dt in enumerate(deltas) if expected > 0 and dt > GAP_FACTOR * expected] + [len(timestamps)]
    return [slice(start, end) for start, end in zip(breaks[:-1], breaks[1:]) if end > start]


def smooth(points: np.ndarray, runs: list[slice], window: int = SMOOTHING_WINDOW) -> np.ndarray:
    """Centred moving average inside each continuous run; run endpoints keep their measured value."""
    smoothed = points.copy()
    half = window // 2
    for run in runs:
        count = run.stop - run.start
        for offset in range(half, count - half):
            smoothed[run.start + offset] = np.mean(points[run.start + offset - half:run.start + offset + half + 1], axis=0)
    return smoothed


def path_segments(timestamps: np.ndarray, points: np.ndarray) -> list[dict[str, float]]:
    """Consecutive-sample steps with gap detection: each has t0, t1, dt and step (0 for jitter or gaps)."""
    if len(timestamps) < 2:
        return []
    deltas = np.diff(timestamps)
    expected = float(np.median(deltas)) if len(deltas) else 0.0
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    segments = []
    for index, dt in enumerate(deltas):
        gap = expected > 0 and dt > GAP_FACTOR * expected
        step = 0.0 if gap or steps[index] < MIN_STEP_M else float(steps[index])
        segments.append({"t0": float(timestamps[index]), "t1": float(timestamps[index + 1]),
                         "dt": float(dt), "step": step, "gap": gap})
    return segments


def summarise(segments: list[dict[str, float]], start: float, end: float,
              positions: np.ndarray, timestamps: np.ndarray) -> dict[str, Any]:
    """Stats over the steps and samples inside [start, end]."""
    inside = [s for s in segments if (s["t0"] + s["t1"]) / 2.0 >= start and (s["t0"] + s["t1"]) / 2.0 <= end]
    distance = sum(s["step"] for s in inside)
    observed = sum(s["dt"] for s in inside if not s["gap"])
    unobserved = sum(s["dt"] for s in inside if s["gap"])
    peak = 0.0
    for offset in range(len(inside) - PEAK_WINDOW + 1):
        window = inside[offset:offset + PEAK_WINDOW]
        span = sum(s["dt"] for s in window if not s["gap"])
        if span > 0 and not any(s["gap"] for s in window):
            peak = max(peak, sum(s["step"] for s in window) / span)
    mask = (timestamps >= start) & (timestamps <= end)
    zone_time = {"front": 0.0, "mid": 0.0, "rear": 0.0, "outside": 0.0}
    base_distances = []
    if mask.any():
        # Each sample stands for one tracking interval; time beyond that (a gap) is unobserved, not a zone.
        deltas = np.diff(timestamps)
        expected = float(np.median(deltas)) if len(deltas) else 1.0
        following = np.append(np.diff(timestamps), expected)
        sample_dt = np.minimum(following, expected)
        for x, y, dt in zip(positions[mask, 0], positions[mask, 1], sample_dt[mask]):
            zone_time[zone_of(float(x), float(y))] += float(dt)
            base_y = HALF / 2 if y <= HALF else HALF * 1.5
            base_distances.append(float(np.hypot(x - COURT_WIDTH / 2, y - base_y)))
        total_zone = sum(zone_time.values())
        zone_fraction = {key: (value / total_zone if total_zone else 0.0) for key, value in zone_time.items()}
    else:
        zone_fraction = zone_time
    return {
        "distance_m": round(distance, 2),
        "observed_s": round(observed, 3),
        "unobserved_s": round(unobserved, 3),
        "mean_speed_mps": round(distance / observed, 3) if observed > 0 else None,
        "peak_speed_mps": round(peak, 3),
        "zone_fraction": {key: round(value, 3) for key, value in zone_fraction.items()},
        "mean_base_distance_m": round(float(np.mean(base_distances)), 3) if base_distances else None,
    }


def movement_report(player_boxes: np.ndarray, homography: list[list[float]], rallies: list[dict[str, Any]],
                    sample_fps: float, rms_residual_m: float) -> dict[str, Any]:
    players = []
    for player_id in sorted(int(value) for value in np.unique(player_boxes[:, 1])):
        timestamps, feet = foot_points(player_boxes, player_id)
        court = smooth(project_to_court(homography, feet), continuous_runs(timestamps)) if len(feet) else np.zeros((0, 2))
        segments = path_segments(timestamps, court)
        span_start = float(timestamps[0]) if len(timestamps) else 0.0
        span_end = float(timestamps[-1]) if len(timestamps) else 0.0
        players.append({
            "player_id": player_id,
            "positions": [{"t": round(float(t), 4), "x": round(float(x), 3), "y": round(float(y), 3)}
                          for t, (x, y) in zip(timestamps, court)],
            "total": summarise(segments, span_start, span_end, court, timestamps),
            "rallies": [{
                "rally_id": rally["id"], "index": rally["index"], "start_ts": rally["start_ts"], "end_ts": rally["end_ts"],
                "stats": summarise(segments, float(rally["start_ts"]), float(rally["end_ts"]), court, timestamps),
            } for rally in rallies],
        })
    return {
        "players": players,
        "sample_fps": sample_fps,
        "calibration_rms_m": rms_residual_m,
        "method": "Bottom-centre of the tracking box mapped through the court calibration; 3-sample centred "
                  "smoothing within continuous tracking runs; steps under 3 cm ignored as jitter; gaps over 1.6× the "
                  f"sample interval counted as unobserved rather than travelled. Speeds are polyline averages over {sample_fps:g} fps "
                  "samples, so they underestimate brief bursts.",
    }
