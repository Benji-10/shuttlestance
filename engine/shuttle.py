"""Shuttlecock flight tracking from motion, with contact moments inferred between flights.

The camera is assumed fixed. In every frame, pixels that changed since the previous frame and
are bright and unsaturated (the shuttle is white) form a motion mask; pixels inside any detected
person box are removed. Small compact blobs in the remaining mask are shuttle candidates, linked
across frames into flights with a constant-velocity predictor.

The shuttle is only visible while it is in flight away from the players: near a contact it is
inside or next to a player box, blurred, or occluded. Gaps are therefore expected and are kept
as gaps. A contact moment is inferred when one flight ends and the next begins within a short
time close to the same player; nothing is claimed about the racket or the shuttle at that instant.
Flight shapes (high arc, flat and fast, ...) describe the tracked path only; they are not shot
names confirmed from racket or shuttle contact.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

MOTION_THRESHOLD = 40          # grey-level change between consecutive frames
BRIGHT_VALUE = 150            # minimum HSV value of the shuttle
MAX_SATURATION = 90           # maximum HSV saturation of the shuttle
MIN_BLOB_AREA = 4
MAX_BLOB_AREA = 600
MAX_BLOB_EXTENT = 60          # bounding-box width/height in pixels (motion blur stretches the shuttle)
PERSON_MARGIN = 14            # pixels added around detected person boxes
PERSON_WINDOW = 0.10          # seconds around a frame in which person boxes count
GATE_FRACTION = 0.035         # linking gate as a fraction of the frame width
MAX_MISSES = 2                # frames a flight may coast without a detection
MIN_HITS = 6                  # detections needed before a blob track counts as a flight
CONTACT_GAP = 0.7             # seconds between two flights that can share a contact
CONTACT_RADIUS = 0.16         # contact radius as a fraction of the frame width
MIN_BODY_CLEARANCE = 0.06     # a flight must at some point be this far (normalised) from every person box


@dataclass
class _Track:
    timestamps: list[float]
    points: list[tuple[float, float]]     # normalised image coordinates
    areas: list[float]
    misses: int = 0
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))   # pixels per frame
    scale: np.ndarray = field(default_factory=lambda: np.ones(2))       # (frame width, frame height)

    @property
    def last_px(self) -> np.ndarray:
        return np.asarray(self.points[-1]) * np.asarray(self.scale)


class ShuttleTracker:
    """Per-frame shuttle candidate detection and flight linking for one video."""

    def __init__(self, frame_width: int, frame_height: int, person_boxes: np.ndarray, person_times: np.ndarray,
                 sample_fps: float):
        self.width = int(frame_width)
        self.height = int(frame_height)
        # All raw person detections (not only the selected players), normalised: t, id, x1, y1, x2, y2, confidence.
        self.person_boxes = np.asarray(person_boxes, dtype=np.float64).reshape(-1, 7)
        self.person_times = np.asarray(person_times, dtype=np.float64)
        self.sample_fps = float(sample_fps)
        self.gate = GATE_FRACTION * self.width
        self.previous_gray: np.ndarray | None = None
        self.tracks: list[_Track] = []
        self.completed: list[_Track] = []
        self.candidate_count = 0
        self.kernel = np.ones((3, 3), np.uint8)

    def person_mask(self, timestamp: float) -> np.ndarray | None:
        near = self.person_boxes[np.abs(self.person_boxes[:, 0] - timestamp) <= PERSON_WINDOW]
        if not len(near):
            return None
        mask = np.zeros((self.height, self.width), np.uint8)
        scale = np.array([self.width, self.height, self.width, self.height])
        for row in near:
            x1, y1, x2, y2 = row[2:6] * scale
            cv2.rectangle(mask, (int(x1) - PERSON_MARGIN, int(y1) - PERSON_MARGIN),
                          (int(x2) + PERSON_MARGIN, int(y2) + PERSON_MARGIN), 255, -1)
        return mask

    def detect(self, frame: np.ndarray, timestamp: float) -> list[tuple[float, float, float]]:
        """Return (x, y, area) in normalised coordinates for shuttle candidates in this frame."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found: list[tuple[float, float, float]] = []
        if self.previous_gray is not None:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            changed = cv2.absdiff(gray, self.previous_gray) > MOTION_THRESHOLD
            bright = (hsv[:, :, 2] > BRIGHT_VALUE) & (hsv[:, :, 1] < MAX_SATURATION)
            motion = (changed & bright).astype(np.uint8) * 255
            mask = self.person_mask(timestamp)
            if mask is not None:
                motion[mask > 0] = 0
            motion = cv2.morphologyEx(motion, cv2.MORPH_CLOSE, self.kernel)
            count, _, stats, centroids = cv2.connectedComponentsWithStats(motion, 8)
            for index in range(1, count):
                x, y, width, height, area = stats[index]
                if MIN_BLOB_AREA <= area <= MAX_BLOB_AREA and width <= MAX_BLOB_EXTENT and height <= MAX_BLOB_EXTENT:
                    found.append((float(centroids[index][0]) / self.width, float(centroids[index][1]) / self.height, float(area)))
        self.previous_gray = gray
        return found

    def step(self, frame: np.ndarray, timestamp: float) -> list[tuple[float, float, float]]:
        """Detect candidates in one frame and update the flight links (one detection per track, one track per detection)."""
        found = self.detect(frame, timestamp)
        self.candidate_count += len(found)
        for track in self.tracks:
            track.misses += 1
        scale = np.array([float(self.width), float(self.height)])
        pairs = []
        for d_index, (x, y, area) in enumerate(found):
            point = np.array([x, y]) * scale
            for t_index, track in enumerate(self.tracks):
                if track.misses > MAX_MISSES:
                    continue
                elapsed = max(timestamp - track.timestamps[-1], 1e-3)
                frames = elapsed * self.sample_fps          # frames since the last hit
                prediction = track.last_px + track.velocity * frames
                distance = float(np.hypot(*(point - prediction)))
                # A young track has no reliable velocity yet, so it gets a wider gate to capture fast starts.
                gate = self.gate * (2.0 if len(track.timestamps) < 3 else 1.0) + 0.6 * float(np.linalg.norm(track.velocity)) * frames
                if distance <= gate:
                    pairs.append((distance + (15.0 if len(track.timestamps) < 3 else 0.0), d_index, t_index))
        pairs.sort()
        used_detections, used_tracks = set(), set()
        for _, d_index, t_index in pairs:
            if d_index in used_detections or t_index in used_tracks:
                continue
            used_detections.add(d_index)
            used_tracks.add(t_index)
            x, y, area = found[d_index]
            self._extend(self.tracks[t_index], timestamp, (x, y), area, scale)
        for d_index, (x, y, area) in enumerate(found):
            if d_index not in used_detections:
                self.tracks.append(_Track([timestamp], [(x, y)], [area], scale=scale))
        still_active = []
        for track in self.tracks:
            (still_active if track.misses <= MAX_MISSES else self.completed).append(track)
        self.tracks = still_active
        return found

    @staticmethod
    def _extend(track: _Track, timestamp: float, point: tuple[float, float], area: float, scale: np.ndarray) -> None:
        new_px = np.asarray(point) * scale
        velocity = new_px - track.last_px if len(track.points) >= 1 else np.zeros(2)
        track.velocity = 0.7 * track.velocity + 0.3 * velocity if track.misses == 1 else velocity
        track.points.append(point)
        track.timestamps.append(timestamp)
        track.areas.append(area)
        track.misses = 0

    def body_distance(self, timestamp: float, point: tuple[float, float]) -> float:
        """Distance (normalised) from a point to the nearest detected person box at about ``timestamp``."""
        return float(np.min([_box_distance(row[2:6], point) for row in self.person_boxes[np.abs(self.person_boxes[:, 0] - timestamp) <= PERSON_WINDOW]] or [1.0]))

    def finish(self) -> dict[str, Any]:
        """Accepted flights with quality metrics in time order, plus how many candidate tracks were discarded."""
        accepted, near_body, short = [], 0, 0
        for track in [*self.completed, *self.tracks]:
            if len(track.timestamps) < MIN_HITS:
                short += 1
                continue
            if max(self.body_distance(t, p) for t, p in zip(track.timestamps, track.points)) < MIN_BODY_CLEARANCE:
                near_body += 1   # white motion that never leaves a player's body: racket, sleeve or shoe
                continue
            accepted.append(summarise_flight(track, self.sample_fps))
        accepted.sort(key=lambda item: item["start_ts"])
        return {"flights": accepted, "discarded_short": short, "discarded_near_body": near_body}


def _quadratic_residual(values: np.ndarray, times: np.ndarray) -> float:
    """RMS residual of a quadratic fit, in the same units as ``values``."""
    if len(values) < 4 or np.ptp(times) <= 0:
        return 0.0
    try:
        fit = np.polyfit(times - times[0], values, 2)
    except np.linalg.LinAlgError:
        return float("inf")
    return float(np.sqrt(np.mean((values - np.polyval(fit, times - times[0])) ** 2)))


def summarise_flight(track: _Track, sample_fps: float) -> dict[str, Any]:
    points = np.asarray(track.points)
    times = np.asarray(track.timestamps)
    span = float(times[-1] - times[0])
    expected = int(round(span * sample_fps)) + 1
    path_px = np.hypot(*np.diff(points, axis=0).T) * track.scale[0]
    return {
        "start_ts": round(float(times[0]), 4), "end_ts": round(float(times[-1]), 4), "duration_s": round(span, 3),
        "hits": int(len(times)),
        "coverage": round(min(1.0, len(times) / max(expected, 1)), 3),
        "smoothness_px": round(max(_quadratic_residual(points[:, 0] * track.scale[0], times),
                                   _quadratic_residual(points[:, 1] * track.scale[1], times)), 2),
        "start": [round(float(points[0, 0]), 4), round(float(points[0, 1]), 4)],
        "end": [round(float(points[-1, 0]), 4), round(float(points[-1, 1]), 4)],
        "apex": [round(float(points[np.argmin(points[:, 1]), 0]), 4), round(float(points[np.argmin(points[:, 1]), 1]), 4)],
        "path_px": round(float(path_px.sum()), 1),
        "mean_speed_px_s": round(float(path_px.sum() / span), 1) if span > 0 else 0.0,
        "points": [[round(float(t), 4), round(float(x), 4), round(float(y), 4)] for t, (x, y) in zip(times, track.points)],
    }


def flight_shape(flight: dict[str, Any]) -> str:
    """A descriptor of the tracked path shape, not a shot name.

    "high arc": the path rises well above both ends; "flat and fast": short and without a
    noticeable rise; "descending": ends clearly lower than it started with little rise;
    otherwise "mixed".
    """
    start_y, end_y, apex_y = flight["start"][1], flight["end"][1], flight["apex"][1]
    rise = min(start_y, end_y) - apex_y          # normalised height of the apex above the higher end
    if rise >= 0.08:
        return "high arc"
    if end_y - start_y >= 0.10:
        return "descending"
    if flight["duration_s"] <= 0.5:
        return "flat and fast"
    return "mixed"


def _box_distance(box: np.ndarray, point: tuple[float, float] | np.ndarray) -> float:
    """Distance from a normalised point to a normalised box (0 inside)."""
    x1, y1, x2, y2 = box
    return float(np.hypot(point[0] - max(x1, min(point[0], x2)), point[1] - max(y1, min(point[1], y2))))


def player_distances(person_boxes: np.ndarray, person_times: np.ndarray, timestamp: float, point: np.ndarray,
                     radius: float) -> dict[int, float]:
    """Distance from ``point`` (normalised) to each player's nearest box within ``radius`` at about ``timestamp``."""
    if not len(person_times):
        return {}
    near = person_boxes[np.abs(person_boxes[:, 0] - timestamp) <= 0.35]
    distances: dict[int, float] = {}
    for row in near:
        distance = _box_distance(row[2:6], point)
        player = int(row[1])
        if distance <= radius and (player not in distances or distance < distances[player]):
            distances[player] = distance
    return distances


def contact_events(flights: list[dict[str, Any]], player_boxes: np.ndarray, player_times: np.ndarray) -> list[dict[str, Any]]:
    """Probable contacts: the gap between two consecutive flights that end and start near the same player.

    The first contact of a rally (or the first after a gap longer than ``CONTACT_GAP``) is attributed to
    the player whose box is closest to where the previous flight ends. Every later contact is attributed
    to the other player, because rallies alternate in singles; body boxes cannot separate two players
    who overlap in the image at the net, and the racket is outside the box. Each event records which of
    the two rules was used. Doubles play is not handled.
    """
    events: list[dict[str, Any]] = []
    previous_player: int | None = None
    players = sorted({int(value) for value in np.unique(player_boxes[:, 1])})
    for previous, following in zip(flights[:-1], flights[1:]):
        gap = following["start_ts"] - previous["end_ts"]
        if gap < -0.05 or gap > CONTACT_GAP:
            previous_player = None
            continue
        end, start = np.asarray(previous["end"]), np.asarray(following["start"])
        position = (end + start) / 2
        other = next((p for p in players if p != previous_player), None) if len(players) == 2 and previous_player in players else None
        if other is not None:
            player, basis = other, "alternation"
        else:
            before = player_distances(player_boxes, player_times, previous["end_ts"], position, CONTACT_RADIUS)
            after = player_distances(player_boxes, player_times, following["start_ts"], position, CONTACT_RADIUS)
            near = sorted(set(before) | set(after), key=lambda p: before.get(p, 0.0) + after.get(p, 0.0))
            if not near:
                continue
            player, basis = near[0], "position"
        previous_player = player
        events.append({
            "ts": round((previous["end_ts"] + following["start_ts"]) / 2, 3),
            "player_id": int(player),
            "basis": basis,
            "position": [round(float(position[0]), 4), round(float(position[1]), 4)],
            "gap_s": round(float(gap), 3),
            "outgoing_shape": flight_shape(following),
        })
    return events


SHUTTLE_METHOD = (
    "White moving blobs outside detected person boxes, linked across consecutive frames by a constant-velocity "
    "predictor; a flight needs at least 6 detections and must move clear of the players. Fast shots can travel "
    "several metres between frames and leave no trackable streak, so flights are tracked mainly when the shuttle "
    "is high and slow. Contacts are inferred from the gap between consecutive flights: the first is attributed to "
    "the player whose box is nearest, every later one to the other player, because rallies alternate in singles. "
    "Each contact records which rule was used. Flight shapes describe the tracked path, not the stroke."
)


def shuttle_report(flights: list[dict[str, Any]], player_boxes: np.ndarray, player_times: np.ndarray,
                   sample_fps: float) -> dict[str, Any]:
    return {
        "flights": [{**flight, "shape": flight_shape(flight)} for flight in flights],
        "contacts": contact_events(flights, player_boxes, player_times),
        "sample_fps": sample_fps,
        "method": SHUTTLE_METHOD,
    }
