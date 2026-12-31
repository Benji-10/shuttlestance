"""Run the official TrackNetV3 checkpoint on a clip and record, per frame, where it believes the shuttle is.

This is a diagnostic runner: it uses the repository's own dataset class (so resizing, the median
background image and normalisation match the official ``predict.py``) and keeps more information than
the official script writes out, namely the heatmap peak of every prediction. The official script only
keeps positions whose heatmaps pass 0.5, which hides how confident the model was on fast shots.

The official script averages overlapping heatmaps; this runner instead averages the peak locations of the
overlapping windows, weighted like the official temporal ensemble and by each peak's height.

Usage::

    python3 scripts/run_tracknetv3.py --repo TRACKNETV3_DIR --checkpoint TrackNet_best.pt \
        --video CLIP.mp4 --out result.json [--stride 1] [--batch-size 4]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True, help="cloned TrackNetV3 repository")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=1, help="sliding step of the 8-frame window")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from dataset import Shuttlecock_Trajectory_Dataset  # noqa: E402
    from utils.general import HEIGHT, WIDTH, get_model  # noqa: E402

    checkpoint = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
    seq_len, bg_mode = checkpoint["param_dict"]["seq_len"], checkpoint["param_dict"]["bg_mode"]
    model = get_model("TrackNet", seq_len, bg_mode)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    parameters = sum(value.numel() for value in model.parameters())

    capture = cv2.VideoCapture(str(args.video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    height, width = frames[0].shape[:2]
    frame_count = len(frames)
    frame_array = np.array(frames)[:, :, :, ::-1]          # BGR -> RGB, as the repository expects
    del frames
    # The official script takes the median over every frame; on long clips that needs several gigabytes,
    # so the median is taken over an evenly spaced sample (the camera is static).
    sample = frame_array[:: max(1, len(frame_array) // 256)]
    median = np.median(sample, 0)
    del sample
    dataset = Shuttlecock_Trajectory_Dataset(
        seq_len=seq_len, sliding_step=args.stride, data_mode="heatmap", bg_mode=bg_mode,
        frame_arr=frame_array, median=median, padding=True,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    print(f"seq_len {seq_len}, bg_mode {bg_mode!r}, parameters {parameters:,}, windows {len(dataset)}, "
          f"input channels {3 * (seq_len + (1 if bg_mode == 'concat' else 0))}", flush=True)

    # Positional weights of the official 'weight' temporal ensemble.
    weight = np.ones(seq_len)
    for i in range(int(np.ceil(seq_len / 2))):
        weight[i] = i + 1
        weight[seq_len - i - 1] = i + 1
    weight /= weight.sum()

    predictions: dict[int, list] = {}
    started = time.time()
    with torch.no_grad():
        for step, (indices, x) in enumerate(loader):
            heat = model(x.float()).numpy()                 # (N, out, H, W): one heatmap per predicted frame of the window
            outputs = heat.shape[1]
            for n in range(heat.shape[0]):
                for channel in range(outputs):
                    position = seq_len - outputs + channel   # frame inside the window this heatmap refers to
                    frame_index = int(indices[n][position][1])
                    plane = heat[n, channel]
                    peak_index = int(np.argmax(plane))
                    py, px = divmod(peak_index, plane.shape[1])
                    predictions.setdefault(frame_index, []).append({
                        "x": px, "y": py, "peak": float(plane[py, px]), "weight": float(weight[position]),
                    })
            if step % 20 == 0:
                print(f"window batch {step}/{len(loader)} ({time.time() - started:.0f} s)", flush=True)
    elapsed = time.time() - started

    results = []
    for frame_index in range(frame_count):
        entries = predictions.get(frame_index, [])
        record = {"frame": frame_index, "t": round(frame_index / fps, 4), "predictions": len(entries)}
        if entries:
            strong = [entry for entry in entries if entry["peak"] > 0.5]
            weights = np.array([entry["weight"] * entry["peak"] for entry in entries])
            record.update({
                "x": round(float(sum(entry["x"] * w for entry, w in zip(entries, weights)) / weights.sum()) * width / WIDTH, 2),
                "y": round(float(sum(entry["y"] * w for entry, w in zip(entries, weights)) / weights.sum()) * height / HEIGHT, 2),
                "peak": round(max(entry["peak"] for entry in entries), 4),
                "strong": len(strong),
                "spread_px": round(float(np.std([entry["x"] for entry in entries]) + np.std([entry["y"] for entry in entries])), 2),
            })
            if strong:
                record["strong_x"] = round(float(np.mean([entry["x"] for entry in strong])) * width / WIDTH, 2)
                record["strong_y"] = round(float(np.mean([entry["y"] for entry in strong])) * height / HEIGHT, 2)
        results.append(record)
    summary = {
        "video": str(args.video), "frames": frame_count, "fps": fps, "width": width, "height": height,
        "seq_len": seq_len, "bg_mode": bg_mode, "parameters": parameters, "stride": args.stride,
        "batch_size": args.batch_size, "seconds": round(elapsed, 1), "torch": torch.__version__,
        "threads": torch.get_num_threads(), "frames_with_strong_peak": sum(1 for r in results if r.get("strong")),
    }
    args.out.write_text(json.dumps({"summary": summary, "frames": results}))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
