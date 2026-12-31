"""TrackNetV3 shuttlecock detector: an optional alternative to the motion detector in ``shuttle.py``.

The network below follows the official TrackNetV3 implementation (MIT License,
https://github.com/qaz812345/TrackNetV3, paper: ACM MMSports 2023) so that the published checkpoint
loads unchanged. The checkpoint is not bundled with this project. It is downloaded on first use from
the authors' Google Drive link and checked against its SHA-256, or placed manually in the models folder.

The detector looks at eight consecutive frames at 512x288 together with a median background image and
returns a heatmap per frame. Unlike the motion detector it needs no player boxes and still finds a
shuttle that motion blur has smeared into a faint streak. It knows nothing about physics or players,
so its per-frame positions are split into flights at sudden changes of direction (contacts) and at
long gaps, and positions inside short gaps are linear interpolations that are marked as such.

Measured on the 14.2 s test clip (2 CPU cores): 0.14 s per frame with non-overlapping windows and
1.15 s per frame with the sliding-window ensemble.
"""
from __future__ import annotations

import hashlib
import math
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

TRACKNET_FILE = "TrackNet_best.pt"
TRACKNET_SHA256 = "df867641a02712b021f04548ff4b1208ddfdb47f629ab2094ceb978667e83b1a"
TRACKNET_DRIVE_ID = "1CfzE87a0f6LhBp0kniSl1-89zaLCZ8cA"
TRACKNET_URL = f"https://drive.google.com/file/d/{TRACKNET_DRIVE_ID}/view"
TRACKNET_VERSION = "TrackNetV3"

HEIGHT, WIDTH = 288, 512          # network input size; frames are resized to this
SEQ_LEN = 8                       # frames per input window
THRESHOLD = 0.5                   # heatmap value above which a pixel counts as shuttle (official value)
MAX_GAP_FRAMES = 3                # a flight may miss this many frames and still continue
MIN_FLIGHT_FRAMES = 3             # fewer visible frames than this is not reported as a flight
TURN_ANGLE_DEG = 60.0             # a sharper change of direction between frames is a contact
MIN_TURN_SPEED_PX = 5.0           # ... but only when the shuttle moves at least this fast on both sides
BACKGROUND_SAMPLES = 48           # frames averaged into the median background image
BACKGROUND_BYTES = 400 * 1024 * 1024   # memory limit for those frames (fewer samples for large frames)
CONTEXT_FRAMES = 8                 # frames read before and after a rally interval so edge frames have context

TRACKNET_METHOD = (
    "A learned detector (TrackNetV3, trained by its authors on badminton broadcast video) looks at eight "
    "consecutive frames plus a median background image and returns a confidence heat map per frame; the "
    "shuttle position is the centre of the region above 0.5. No player boxes are used. A flight ends at a "
    "sudden change of direction (a contact) or at a gap longer than three frames; positions inside shorter "
    "gaps are straight-line interpolations and are marked as estimated, not measured."
)


# ----------------------------------------------------------------------------------------------
# Network (identical layout and parameter names to the official implementation)
# ----------------------------------------------------------------------------------------------
def _block(in_dim: int, out_dim: int, count: int):
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            for index in range(1, count + 1):
                setattr(self, f"conv_{index}", _conv_block(in_dim if index == 1 else out_dim, out_dim))

        def forward(self, x):
            for index in range(1, count + 1):
                x = getattr(self, f"conv_{index}")(x)
            return x

    return Block()


def _conv_block(in_dim: int, out_dim: int):
    import torch.nn as nn

    class ConvBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding="same", bias=False)
            self.bn = nn.BatchNorm2d(out_dim)
            self.relu = nn.ReLU()

        def forward(self, x):
            return self.relu(self.bn(self.conv(x)))

    return ConvBlock()


def build_tracknet(seq_len: int = SEQ_LEN):
    """Return the TrackNetV3 network with the background-concatenation input used by the published checkpoint."""
    import torch
    import torch.nn as nn

    class TrackNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.down_block_1 = _block((seq_len + 1) * 3, 64, 2)
            self.down_block_2 = _block(64, 128, 2)
            self.down_block_3 = _block(128, 256, 3)
            self.bottleneck = _block(256, 512, 3)
            self.up_block_1 = _block(768, 256, 3)
            self.up_block_2 = _block(384, 128, 2)
            self.up_block_3 = _block(192, 64, 2)
            self.predictor = nn.Conv2d(64, seq_len, (1, 1))
            self.sigmoid = nn.Sigmoid()

        def forward(self, x):
            pool = nn.MaxPool2d((2, 2), stride=(2, 2))
            up = nn.Upsample(scale_factor=2)
            x1 = self.down_block_1(x)
            x2 = self.down_block_2(pool(x1))
            x3 = self.down_block_3(pool(x2))
            x = self.bottleneck(pool(x3))
            x = self.up_block_1(torch.cat([up(x), x3], dim=1))
            x = self.up_block_2(torch.cat([up(x), x2], dim=1))
            x = self.up_block_3(torch.cat([up(x), x1], dim=1))
            return self.sigmoid(self.predictor(x))

    return TrackNet()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_checkpoint(models_dir: Path) -> Path:
    """Return the verified TrackNetV3 checkpoint, downloading it on first use.

    The authors distribute the checkpoint inside a zip archive on Google Drive. Raises ``RuntimeError``
    with instructions when the file is missing and cannot be downloaded, or when its hash does not match
    the published checkpoint.
    """
    path = models_dir / TRACKNET_FILE
    if not path.exists():
        try:
            import gdown  # optional dependency, only needed for the one-off download
        except ImportError as error:
            raise RuntimeError(
                f"TrackNetV3 weights are not installed. Either run 'pip install gdown' and try again, or "
                f"download {TRACKNET_URL}, unzip the archive and copy {TRACKNET_FILE} to {path}."
            ) from error
        models_dir.mkdir(parents=True, exist_ok=True)
        manual = f"Download {TRACKNET_URL}, unzip the archive and copy {TRACKNET_FILE} to {path}."
        with tempfile.TemporaryDirectory(dir=models_dir) as workdir:
            archive = Path(workdir) / "TrackNetV3.zip"
            try:
                gdown.download(id=TRACKNET_DRIVE_ID, output=str(archive), quiet=True)
            except Exception as error:
                raise RuntimeError(f"Could not download the TrackNetV3 weights ({type(error).__name__}). {manual}") from error
            candidate = Path(workdir) / TRACKNET_FILE
            try:
                with zipfile.ZipFile(archive) as bundle:
                    member = next(name for name in bundle.namelist() if name.endswith(TRACKNET_FILE))
                    with bundle.open(member) as source, candidate.open("wb") as target:
                        target.write(source.read())
            except (zipfile.BadZipFile, StopIteration, OSError) as error:
                raise RuntimeError(f"The TrackNetV3 download was not the expected archive. {manual}") from error
            if sha256_file(candidate) != TRACKNET_SHA256:
                raise RuntimeError(
                    f"The downloaded TrackNetV3 checkpoint does not match the published file (SHA-256 {TRACKNET_SHA256}). {manual}"
                )
            candidate.replace(path)
    if sha256_file(path) != TRACKNET_SHA256:
        raise RuntimeError(f"{path} is not the published TrackNetV3 checkpoint (expected SHA-256 {TRACKNET_SHA256}).")
    return path


def load_tracknet(path: Path, device: str):
    """Load the checkpoint into evaluation mode on ``device``."""
    import torch

    model = build_tracknet()
    checkpoint = torch.load(str(path), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model


def median_background(video_path: Path, frame_count: int) -> np.ndarray:
    """Median RGB frame from evenly spaced frames of a clip (the camera is assumed fixed).

    Up to ``BACKGROUND_SAMPLES`` frames are used; for large frames fewer, so that the stack of samples
    stays below about 400 MB.
    """
    capture = cv2.VideoCapture(str(video_path))
    pixels = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) * int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    samples = max(8, min(BACKGROUND_SAMPLES, BACKGROUND_BYTES // max(pixels * 3, 1)))
    capture = cv2.VideoCapture(str(video_path))
    images = []
    for index in np.linspace(0, max(frame_count - 1, 0), min(samples, max(frame_count, 1))).astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if ok:
            images.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    if not images:
        raise RuntimeError("No frames could be read to build the background image")
    return np.median(np.stack(images), axis=0).astype(np.uint8)


def prepare_window(frames: list[np.ndarray], background: np.ndarray) -> np.ndarray:
    """Stack background + frames into the (27, 288, 512) input tensor, scaled to 0..1."""
    from PIL import Image

    def resize(image: np.ndarray) -> np.ndarray:
        return np.array(Image.fromarray(image).resize((WIDTH, HEIGHT), Image.BICUBIC))

    layers = [np.moveaxis(resize(background), -1, 0)]
    for frame in frames:
        layers.append(np.moveaxis(resize(frame[:, :, ::-1]), -1, 0))     # BGR -> RGB
    return np.concatenate(layers, axis=0).astype(np.float32) / 255.0     # (27, 288, 512)


def locate(plane: np.ndarray) -> tuple[float, float, float] | None:
    """Centre (x, y in network pixels) and peak of the region above the threshold around the hottest pixel."""
    peak_index = int(np.argmax(plane))
    y, x = divmod(peak_index, plane.shape[1])
    peak = float(plane[y, x])
    if peak < THRESHOLD:
        return None
    count, labels, _, _ = cv2.connectedComponentsWithStats((plane >= THRESHOLD).astype(np.uint8), 8)
    label = labels[y, x]
    if label == 0:
        return None
    ys, xs = np.nonzero(labels == label)
    weights = plane[ys, xs]
    return (float((xs * weights).sum() / weights.sum()), float((ys * weights).sum() / weights.sum()), peak)


class TrackNetDetector:
    """Per-frame shuttle positions for a sequence of frames, fed one frame at a time.

    Only eight frames are held at any time, so long videos can be processed in a single pass. ``push``
    returns the records of frames whose heat maps are complete; ``flush`` finishes the rest.
    """

    def __init__(self, checkpoint: Path, background: np.ndarray, device: str = "cpu", ensemble: bool = False):
        import torch

        self.torch = torch
        self.device = device
        self.model = load_tracknet(checkpoint, device)
        self.background = background
        self.ensemble = ensemble
        weights = np.ones(SEQ_LEN)
        for index in range(math.ceil(SEQ_LEN / 2)):
            weights[index] = index + 1
            weights[SEQ_LEN - index - 1] = index + 1
        self.weights = weights / weights.sum()
        self.window_seconds = 0.0
        self.windows = 0
        self.reset()

    def reset(self) -> None:
        """Forget all frames, for the next sequence."""
        self.frames: list[np.ndarray] = []                 # frames of the window being built (or the last eight)
        self.times: list[float] = []                       # timestamp of every frame pushed
        self.base = 0                                      # absolute index of self.frames[0] when not ensembling
        self.finalised = 0                                 # frames whose records have been returned
        self.heatmaps: dict[int, list[tuple[np.ndarray, float]]] = {}

    def _heat(self, frames: list[np.ndarray]) -> np.ndarray:
        """Heat maps (seq_len, HEIGHT, WIDTH) for one window of SEQ_LEN frames."""
        import time

        tensor = self.torch.from_numpy(prepare_window(frames, self.background)).unsqueeze(0).to(self.device)
        started = time.time()
        with self.torch.no_grad():
            heat = self.model(tensor)[0].cpu().numpy()
        self.window_seconds += time.time() - started
        self.windows += 1
        return heat

    def _run_window(self, start: int, frames: list[np.ndarray]) -> None:
        """Predict one window and add its heat maps to the frames it covers (``start`` is the first frame's index)."""
        if len(frames) < SEQ_LEN:
            frames = frames + [frames[-1]] * (SEQ_LEN - len(frames))
        heat = self._heat(frames)
        for channel in range(SEQ_LEN):
            frame_index = start + channel
            if frame_index < len(self.times):
                self.heatmaps.setdefault(frame_index, []).append((heat[channel], float(self.weights[channel])))

    def _record(self, index: int) -> dict[str, Any]:
        entries = self.heatmaps.pop(index)
        blended = sum(heat * weight for heat, weight in entries) / sum(weight for _, weight in entries)
        found = locate(blended)
        if found is None:
            return {"t": round(float(self.times[index]), 4), "x": None, "y": None,
                    "confidence": round(float(blended.max()), 4), "visible": False}
        x, y, peak = found
        return {"t": round(float(self.times[index]), 4), "x": round(x / WIDTH, 6), "y": round(y / HEIGHT, 6),
                "confidence": round(peak, 4), "visible": True}

    def _completed(self) -> list[dict[str, Any]]:
        """Records of the frames that have received every heat map contribution, in frame order."""
        return [self._record(index) for index in sorted(self.heatmaps) if index < self.finalised]

    def push(self, frame: np.ndarray, timestamp: float) -> list[dict[str, Any]]:
        """Add the next frame of the sequence; return the records of the frames whose heat maps are now complete.

        With ``ensemble`` off, frames are predicted in non-overlapping windows of eight (eight times
        cheaper). With it on, every frame is predicted from up to eight overlapping windows and the heat
        maps are averaged with the positional weights of the official implementation.
        """
        index = len(self.times)
        self.times.append(float(timestamp))
        if self.ensemble:
            self.frames = (self.frames + [frame])[-SEQ_LEN:]
            if index >= SEQ_LEN - 1:
                self._run_window(index - SEQ_LEN + 1, self.frames)
                self.finalised = index - SEQ_LEN + 2          # frames up to the window start have every contribution
        else:
            self.frames.append(frame)
            if len(self.frames) == SEQ_LEN:
                self._run_window(self.base, self.frames)
                self.frames = []
                self.base += SEQ_LEN
                self.finalised = self.base
        return self._completed()

    def flush(self) -> list[dict[str, Any]]:
        """Finish the sequence and return the records of all remaining frames."""
        if not self.times:
            return []
        if self.ensemble:
            # The official script runs the last windows with the final frame repeated.
            last = self.frames[-1]
            for start in range(max(len(self.times) - SEQ_LEN + 1, 0), len(self.times)):
                available = len(self.times) - start
                self._run_window(start, self.frames[-available:] + [last] * (SEQ_LEN - available))
        elif self.frames:
            self._run_window(self.base, self.frames)
        self.finalised = len(self.times)
        return self._completed()

    def detect(self, frames: list[np.ndarray], timestamps: list[float]) -> list[dict[str, Any]]:
        """Return one record per input frame: normalised x, y, the heat map peak and whether it passes the threshold."""
        self.reset()
        records = []
        for frame, timestamp in zip(frames, timestamps):
            records.extend(self.push(frame, timestamp))
        records.extend(self.flush())
        return records


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    norms = float(np.linalg.norm(a)) * float(np.linalg.norm(b))
    if norms <= 0:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b)) / norms))))


def flights_from_positions(frames: list[dict[str, Any]], frame_rate: float, width: int, height: int) -> dict[str, Any]:
    """Split per-frame detections into flights and summarise each one.

    A flight ends at a gap longer than ``MAX_GAP_FRAMES`` or at a sharp change of direction between two
    frames, which is where a racket changed the shuttle's path. Frames between the visible frames of a
    flight (up to the gap limit) are straight-line interpolations and carry state 1.
    """
    visible = [(index, frame) for index, frame in enumerate(frames) if frame.get("visible") and frame.get("x") is not None]
    segments: list[list[tuple[int, dict]]] = []
    current: list[tuple[int, dict]] = []
    for item in visible:
        if current:
            previous = current[-1]
            gap = item[0] - previous[0] - 1
            split = gap > MAX_GAP_FRAMES
            if not split and len(current) >= 2:
                before = current[-2]
                v_in = np.array([(previous[1]["x"] - before[1]["x"]) * width, (previous[1]["y"] - before[1]["y"]) * height]) / max(previous[0] - before[0], 1)
                v_out = np.array([(item[1]["x"] - previous[1]["x"]) * width, (item[1]["y"] - previous[1]["y"]) * height]) / max(item[0] - previous[0], 1)
                speed_in, speed_out = float(np.linalg.norm(v_in)), float(np.linalg.norm(v_out))
                if speed_in >= MIN_TURN_SPEED_PX and speed_out >= MIN_TURN_SPEED_PX and _angle_deg(v_in, v_out) > TURN_ANGLE_DEG:
                    split = True
                elif speed_out > 3.0 * max(speed_in, 10.0):
                    split = True          # an impossible jump: a different object or a contact with a large gap
            if split:
                segments.append(current)
                current = []
        current.append(item)
    if current:
        segments.append(current)

    flights = []
    dropped = 0
    for segment in segments:
        if len(segment) < MIN_FLIGHT_FRAMES:
            dropped += 1
            continue
        first, last = segment[0][0], segment[-1][0]
        by_index = dict(segment)
        times, xs, ys, states, confidences = [], [], [], [], []
        for index in range(first, last + 1):
            frame = frames[index]
            times.append(frame["t"])
            if index in by_index:
                xs.append(by_index[index]["x"] * width)
                ys.append(by_index[index]["y"] * height)
                states.append(0)
                confidences.append(by_index[index]["confidence"])
            else:
                before = max(i for i in by_index if i < index)
                after = min(i for i in by_index if i > index)
                ratio = (index - before) / (after - before)
                xs.append((by_index[before]["x"] + ratio * (by_index[after]["x"] - by_index[before]["x"])) * width)
                ys.append((by_index[before]["y"] + ratio * (by_index[after]["y"] - by_index[before]["y"])) * height)
                states.append(1)
        xs, ys, times = np.asarray(xs), np.asarray(ys), np.asarray(times)
        span = float(times[-1] - times[0])
        steps = np.hypot(np.diff(xs), np.diff(ys))
        path_px = float(steps.sum())
        apex_index = int(np.argmin(ys))
        flights.append({
            "start_ts": round(float(times[0]), 4), "end_ts": round(float(times[-1]), 4), "duration_s": round(span, 3),
            "hits": int(len(segment)),
            "coverage": round(min(1.0, len(segment) / (round(span * frame_rate) + 1)), 3),
            "smoothness_px": round(max(_quadratic_residual(xs, times), _quadratic_residual(ys, times)), 2),
            "start": [round(float(xs[0]) / width, 4), round(float(ys[0]) / height, 4)],
            "end": [round(float(xs[-1]) / width, 4), round(float(ys[-1]) / height, 4)],
            "apex": [round(float(xs[apex_index]) / width, 4), round(float(ys[apex_index]) / height, 4)],
            "path_px": round(path_px, 1),
            "mean_speed_px_s": round(path_px / span, 1) if span > 0 else 0.0,
            "confidence": round(float(np.mean(confidences)), 3),
            "points": [[round(float(t), 4), round(float(x) / width, 4), round(float(y) / height, 4)] for t, x, y in zip(times, xs, ys)],
            "point_states": states,
        })
    return {"flights": flights, "dropped_short": dropped, "visible_frames": len(visible)}


def _quadratic_residual(values: np.ndarray, times: np.ndarray) -> float:
    """RMS residual of a quadratic fit, in pixels (a smooth flight has a small value)."""
    if len(values) < 4 or np.ptp(times) <= 0:
        return 0.0
    try:
        fit = np.polyfit(times - times[0], values, 2)
    except np.linalg.LinAlgError:
        return float("inf")
    return float(np.sqrt(np.mean((values - np.polyval(fit, times - times[0])) ** 2)))
