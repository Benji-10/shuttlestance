"""Measure audio/video alignment of a stream-copied cut against the source, from decoded content.

Builds a 6 s clip (30 fps, GOP 30, no scene cuts) whose audio has a 5 ms 1 kHz burst every
0.5 s, starting at t=0. For a cut starting on the keyframe at 1.0 s the first burst in the
cut's audio is the source burst at 1.0 s, which coincides with the first video frame. Any
difference between the burst onset position and the video stream start is an A/V sync error.
"""
import json
import subprocess
import sys

import numpy as np

SRC = "/tmp/synctest/bursts.mp4"
RATE = 48000


def run(args):
    return subprocess.run(args, capture_output=True, check=True).stdout


def build():
    subprocess.run(["mkdir", "-p", "/tmp/synctest"], check=True)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30",
         "-f", "lavfi", "-i", f"aevalsrc=0.9*sin(2*PI*1000*t)*lt(mod(t\\,0.5)\\,0.005):s={RATE}",
         "-t", "6", "-c:v", "libx264", "-g", "30", "-keyint_min", "30", "-sc_threshold", "0",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", SRC],
        check=True,
    )


def audio(path):
    raw = run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(RATE), "-"])
    return np.frombuffer(raw, dtype="<f4").astype(np.float64)


def start_times(path):
    out = run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,start_time", "-of", "json", path])
    return {s["codec_type"]: float(s.get("start_time", "nan")) for s in json.loads(out)["streams"]}


def bursts(samples, threshold=0.05):
    envelope = np.convolve(np.abs(samples), np.ones(48) / 48, mode="same")
    above = envelope > threshold
    onsets = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    return onsets


def first_video_frame(path):
    raw = run(["ffmpeg", "-v", "error", "-i", path, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
    return np.frombuffer(raw, dtype=np.uint8).astype(np.int16)


def source_frames():
    raw = run(["ffmpeg", "-v", "error", "-i", SRC, "-f", "rawvideo", "-pix_fmt", "gray", "-"])
    size = 160 * 120
    data = np.frombuffer(raw, dtype=np.uint8)
    return data[: len(data) // size * size].reshape(-1, size).astype(np.int16)


def report(cut, expected_start):
    frames = source_frames()
    first = first_video_frame(cut)
    frame = int(np.argmin(np.mean(np.abs(frames - first), axis=1)))
    samples = audio(cut)
    onsets = bursts(samples)
    times = start_times(cut)
    burst_index = round(expected_start / 0.5)
    burst_source_time = burst_index * 0.5
    # Position of that burst in the cut's own timeline, from the audio stream's start.
    onset = onsets[0] if len(onsets) else -1
    burst_in_cut = onset / RATE + times["audio"]
    video_in_cut = times["video"]
    print(json.dumps({
        "cut": cut.split("/")[-1], "first_frame_source_time": round(frame / 30, 6),
        "video_start": round(video_in_cut, 6), "audio_start": round(times["audio"], 6),
        "first_burst_samples": int(onset), "first_burst_in_cut_timeline": round(burst_in_cut, 6),
        "burst_source_time": burst_source_time,
        "av_sync_error_ms": round((burst_in_cut - video_in_cut - (burst_source_time - frame / 30)) * 1000, 2),
        "burst_count": int(len(onsets)),
    }))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        build()
        print("built", SRC)
    else:
        report(sys.argv[1], float(sys.argv[2]))
