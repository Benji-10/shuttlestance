"""Badminton court geometry and image→court calibration.

Court coordinates are metres, with the origin at the intersection of the left
doubles sideline and one back boundary line: x runs across the width (0–6.10),
y along the length (0–13.40). Which back line is "near" is only a label for the
person clicking points; the geometry does not depend on the camera side.

A calibration is a homography from normalised image coordinates to court
coordinates, fitted from user-clicked reference points. The fit residual is
reported so the uncertainty of every derived metric is visible.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

COURT_LENGTH = 13.40
COURT_WIDTH = 6.10
SINGLES_SIDE_INSET = (COURT_WIDTH - 5.18) / 2  # 0.46 m
SHORT_SERVICE_FROM_NET = 1.98
DOUBLES_LONG_SERVICE = 0.76  # from the back boundary line
HALF = COURT_LENGTH / 2
SHORT_SERVICE = HALF - SHORT_SERVICE_FROM_NET  # 4.72 m from the back boundary line

# Reference points a user can click, with their court coordinates (x, y) in metres.
REFERENCE_POINTS: dict[str, tuple[float, float]] = {
    "back_left_a": (0.0, 0.0),
    "back_right_a": (COURT_WIDTH, 0.0),
    "back_left_b": (0.0, COURT_LENGTH),
    "back_right_b": (COURT_WIDTH, COURT_LENGTH),
    "short_left_a": (0.0, SHORT_SERVICE),
    "short_centre_a": (COURT_WIDTH / 2, SHORT_SERVICE),
    "short_right_a": (COURT_WIDTH, SHORT_SERVICE),
    "short_left_b": (0.0, COURT_LENGTH - SHORT_SERVICE),
    "short_centre_b": (COURT_WIDTH / 2, COURT_LENGTH - SHORT_SERVICE),
    "short_right_b": (COURT_WIDTH, COURT_LENGTH - SHORT_SERVICE),
    "long_left_a": (0.0, DOUBLES_LONG_SERVICE),
    "long_centre_a": (COURT_WIDTH / 2, DOUBLES_LONG_SERVICE),
    "long_right_a": (COURT_WIDTH, DOUBLES_LONG_SERVICE),
    "long_left_b": (0.0, COURT_LENGTH - DOUBLES_LONG_SERVICE),
    "long_centre_b": (COURT_WIDTH / 2, COURT_LENGTH - DOUBLES_LONG_SERVICE),
    "long_right_b": (COURT_WIDTH, COURT_LENGTH - DOUBLES_LONG_SERVICE),
}

REFERENCE_LABELS: dict[str, str] = {
    "back_left_a": "Back line, left doubles sideline (side A)",
    "back_right_a": "Back line, right doubles sideline (side A)",
    "back_left_b": "Back line, left doubles sideline (side B)",
    "back_right_b": "Back line, right doubles sideline (side B)",
    "short_left_a": "Short service line, left sideline (side A)",
    "short_centre_a": "Short service line, centre line (side A)",
    "short_right_a": "Short service line, right sideline (side A)",
    "short_left_b": "Short service line, left sideline (side B)",
    "short_centre_b": "Short service line, centre line (side B)",
    "short_right_b": "Short service line, right sideline (side B)",
    "long_left_a": "Doubles long service line, left sideline (side A)",
    "long_centre_a": "Doubles long service line, centre line (side A)",
    "long_right_a": "Doubles long service line, right sideline (side A)",
    "long_left_b": "Doubles long service line, left sideline (side B)",
    "long_centre_b": "Doubles long service line, centre line (side B)",
    "long_right_b": "Doubles long service line, right sideline (side B)",
}

MINIMUM_POINTS = 4

# Painted court lines as polylines in court coordinates (metres).
COURT_LINES: list[list[tuple[float, float]]] = [
    [(0.0, 0.0), (COURT_WIDTH, 0.0), (COURT_WIDTH, COURT_LENGTH), (0.0, COURT_LENGTH), (0.0, 0.0)],
    [(0.0, SHORT_SERVICE), (COURT_WIDTH, SHORT_SERVICE)],
    [(0.0, COURT_LENGTH - SHORT_SERVICE), (COURT_WIDTH, COURT_LENGTH - SHORT_SERVICE)],
    [(0.0, DOUBLES_LONG_SERVICE), (COURT_WIDTH, DOUBLES_LONG_SERVICE)],
    [(0.0, COURT_LENGTH - DOUBLES_LONG_SERVICE), (COURT_WIDTH, COURT_LENGTH - DOUBLES_LONG_SERVICE)],
    [(COURT_WIDTH / 2, 0.0), (COURT_WIDTH / 2, SHORT_SERVICE)],
    [(COURT_WIDTH / 2, COURT_LENGTH - SHORT_SERVICE), (COURT_WIDTH / 2, COURT_LENGTH)],
    # The centre line joins the short service line to the back boundary line; the short service
    # line itself is 1.98 m from the net.
    [(SINGLES_SIDE_INSET, 0.0), (SINGLES_SIDE_INSET, COURT_LENGTH)],
    [(COURT_WIDTH - SINGLES_SIDE_INSET, 0.0), (COURT_WIDTH - SINGLES_SIDE_INSET, COURT_LENGTH)],
]
NET_LINE = [(0.0, HALF), (COURT_WIDTH, HALF)]


class CalibrationError(ValueError):
    """The calibration request is invalid; the message is safe to show to the user."""


def reference_catalogue() -> list[dict[str, Any]]:
    return [{"id": key, "label": REFERENCE_LABELS[key], "court": list(point)} for key, point in REFERENCE_POINTS.items()]


def fit_homography(points: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit image→court homography from ``[{"ref", "x", "y"}]`` points (normalised image coordinates)."""
    seen: dict[str, tuple[float, float]] = {}
    for point in points:
        ref = point.get("ref")
        if ref not in REFERENCE_POINTS:
            raise CalibrationError(f"Unknown court reference point: {ref}")
        x, y = float(point["x"]), float(point["y"])
        if not (math.isfinite(x) and math.isfinite(y) and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise CalibrationError("Calibration points must lie inside the frame (0–1 normalised coordinates)")
        seen[ref] = (x, y)
    if len(seen) < MINIMUM_POINTS:
        raise CalibrationError(f"Mark at least {MINIMUM_POINTS} court reference points (the four back-line corners)")
    refs = list(seen)
    image = np.array([seen[ref] for ref in refs], dtype=np.float64)
    court = np.array([REFERENCE_POINTS[ref] for ref in refs], dtype=np.float64)
    if cv2.contourArea(image.astype(np.float32)) <= 1e-6:
        raise CalibrationError("The marked points are collinear or too close together; spread them around the court")
    matrix, _ = cv2.findHomography(image, court, 0)
    if matrix is None:
        raise CalibrationError("A court mapping could not be computed from these points")
    projected = cv2.perspectiveTransform(image.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    errors = np.linalg.norm(projected - court, axis=1)
    return {
        "homography": matrix.tolist(),
        "inverse": np.linalg.inv(matrix).tolist(),
        "points": [{"ref": ref, "x": seen[ref][0], "y": seen[ref][1], "error_m": float(errors[index])}
                   for index, ref in enumerate(refs)],
        "rms_residual_m": float(np.sqrt(np.mean(errors ** 2))),
        "max_residual_m": float(np.max(errors)),
        "point_count": len(refs),
    }


def project_to_court(homography: list[list[float]], points: np.ndarray) -> np.ndarray:
    """Map an (N, 2) array of normalised image points to court metres (N, 2)."""
    matrix = np.array(homography, dtype=np.float64)
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float64).reshape(-1, 1, 2), matrix).reshape(-1, 2)


def court_overlay(inverse: list[list[float]], samples: int = 64) -> list[list[list[float]]]:
    """Court lines mapped back into normalised image coordinates for drawing over the video."""
    matrix = np.array(inverse, dtype=np.float64)
    overlay: list[list[list[float]]] = []
    for line in COURT_LINES + [NET_LINE]:
        dense = []
        for (ax, ay), (bx, by) in zip(line[:-1], line[1:]):
            for t in np.linspace(0.0, 1.0, samples, endpoint=False):
                dense.append((ax + (bx - ax) * t, ay + (by - ay) * t))
        dense.append(line[-1])
        image = cv2.perspectiveTransform(np.array(dense, dtype=np.float64).reshape(-1, 1, 2), matrix).reshape(-1, 2)
        overlay.append(image.tolist())
    return overlay


def zone_of(x: float, y: float) -> str:
    """Name the area a court position falls in, relative to the nearest net side."""
    depth = HALF - y if y <= HALF else y - HALF  # distance from the net line
    if depth > HALF or abs(x - COURT_WIDTH / 2) > COURT_WIDTH / 2:
        return "outside"
    if depth >= HALF - DOUBLES_LONG_SERVICE:
        return "rear"
    if depth >= SHORT_SERVICE_FROM_NET:
        return "mid"
    return "front"
