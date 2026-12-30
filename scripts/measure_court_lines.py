#!/usr/bin/env python3
"""Measure painted court lines on a frame and report their intersections.

Given approximate image positions of the court's horizontal lines and sidelines,
this refines each line from the white pixels around it and prints the
intersections in normalised image coordinates, ready for a calibration. It is a
validation helper for a fixed camera over a white-lined court; it is not part of
the product (users mark points by clicking).

    python3 scripts/measure_court_lines.py FRAME.png --width 1280 --height 720 \
        --horizontal back_a=643 long_a=609 short_a=466.5 short_b=361 long_b=281 back_b=268 \
        --sideline left_doubles=435.5@276+315@622 right_doubles=846.5@276+971@622 centre=640.5@276+642@622

Row guesses need only be within a few pixels; the bright, thin painted line nearest each guess is
used. Two points per sideline define the starting line, which is then refitted from every row.
"""
from __future__ import annotations

import argparse
import json
import sys

import cv2
import numpy as np


def white_mask(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (0, 0, 165), (180, 70, 255))


def runs(values: np.ndarray, offset: float = 0.0) -> list[tuple[float, int]]:
    """Centres and widths of contiguous non-zero stretches in a 1-D mask."""
    indices = np.flatnonzero(values)
    if indices.size == 0:
        return []
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    return [(float(group.mean()) + offset, int(group.size)) for group in groups]


def robust_line(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    """Least-squares y = a*x + b, refitted without samples further than 1 px from the first fit."""
    a, b = np.polyfit(xs, ys, 1)
    keep = np.abs(ys - (a * xs + b)) <= 1.0
    if keep.sum() >= 10:
        a, b = np.polyfit(xs[keep], ys[keep], 1)
    return float(a), float(b)


def refine_sideline(mask: np.ndarray, name: str, initial: tuple[float, float], rows: tuple[int, int], exclude: list[tuple[float, float]]) -> dict:
    """Fit x = a*y + b to the white run nearest the current line on each row; ``initial`` is (a, b)."""
    lo, hi = rows
    a, b = initial
    gate = 3.0
    for _ in range(3):
        samples = []
        for y in range(lo, hi):
            if any(abs(y - line) <= half for line, half in exclude):
                continue
            predicted = a * y + b
            start = max(0, int(predicted) - 45)
            candidates = [(x, w) for x, w in runs(mask[y, start:int(predicted) + 46], start) if 1 <= w <= 9 and abs(x - predicted) <= gate]
            if candidates:
                samples.append((y, min(candidates, key=lambda item: abs(item[0] - predicted))[0]))
        if len(samples) < 10:
            sys.exit(f"sideline {name}: too few samples ({len(samples)})")
        ys = np.array([y for y, _ in samples], dtype=np.float64)
        xs = np.array([x for _, x in samples], dtype=np.float64)
        a, b = robust_line(ys, xs)  # x as a function of y
    residual = xs - (a * ys + b)
    return {"name": name, "a": a, "b": b, "samples": int(len(samples)), "rms_px": float(np.sqrt(np.mean(residual ** 2)))}


def refine_horizontal(mask: np.ndarray, value: np.ndarray, name: str, y_guess: float, columns: tuple[int, int], skip: list[float]) -> dict:
    """Fit y = a*x + b; on each column the brightest thin white run near the current line is the painted line
    (dim floor rows next to a line's shadow can pass the white threshold)."""
    lo, hi = columns
    a, b = 0.0, y_guess
    gate = 4.0
    for _ in range(2):
        samples = []
        for x in range(lo, hi):
            if any(abs(x - s) <= 6 for s in skip):
                continue
            predicted = a * x + b
            start = max(0, int(predicted) - 6)
            candidates = [(y, w) for y, w in runs(mask[start:int(predicted) + 7, x], start) if 1 <= w <= 3 and abs(y - predicted) <= gate]
            if candidates:
                brightness = {y: value[start:int(predicted) + 7, x][max(0, int(y) - start): int(y) - start + 1].mean() for y, _ in candidates}
                best = max(candidates, key=lambda item: (brightness[item[0]], -abs(item[0] - predicted)))
                samples.append((x, best[0]))
        if len(samples) < 20:
            sys.exit(f"horizontal {name}: too few samples ({len(samples)})")
        xs = np.array([x for x, _ in samples], dtype=np.float64)
        ys = np.array([y for _, y in samples], dtype=np.float64)
        a, b = robust_line(xs, ys)
    residual = ys - (a * xs + b)
    return {"name": name, "a": a, "b": b, "samples": int(len(samples)), "rms_px": float(np.sqrt(np.mean(residual ** 2)))}


def intersect(side: dict, horizontal: dict) -> tuple[float, float]:
    # x = s.a*y + s.b ; y = h.a*x + h.b  →  x = s.a*(h.a*x + h.b) + s.b
    x = (side["a"] * horizontal["b"] + side["b"]) / (1 - side["a"] * horizontal["a"])
    return x, horizontal["a"] * x + horizontal["b"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("frame")
    parser.add_argument("--width", type=int, required=True, help="frame width the guesses refer to")
    parser.add_argument("--height", type=int, required=True, help="frame height the guesses refer to")
    parser.add_argument("--horizontal", nargs="+", required=True, help="name=y_guess (side a is the near/low side)")
    parser.add_argument("--sideline", nargs="+", required=True, help="name=x1@y1+x2@y2 (two points on the line)")
    parser.add_argument("--sideline-rows", nargs=2, type=int, default=[270, 640])
    parser.add_argument("--horizontal-columns", nargs=2, type=int, default=[480, 800], help="columns sampled for horizontal lines")
    parser.add_argument("--json", help="also write the result to this file")
    args = parser.parse_args()

    image = cv2.imread(args.frame)
    if image is None:
        sys.exit(f"cannot read {args.frame}")
    if image.shape[1] != args.width or image.shape[0] != args.height:
        image = cv2.resize(image, (args.width, args.height), interpolation=cv2.INTER_AREA)
    mask = white_mask(image)
    value_channel = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float64)
    height, width = mask.shape

    horizontals = {}
    for item in args.horizontal:
        name, value = item.split("=")
        horizontals[name] = refine_horizontal(mask, value_channel, name, float(value), tuple(args.horizontal_columns), [])
    exclude = [(line["a"] * width / 2 + line["b"], 3.0) for line in horizontals.values()]

    sidelines = {}
    for item in args.sideline:
        name, value = item.split("=")
        (x1, y1), (x2, y2) = (part.split("@") for part in value.split("+"))
        x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
        slope = (x2 - x1) / (y2 - y1)
        sidelines[name] = refine_sideline(mask, name, (slope, x1 - slope * y1), tuple(args.sideline_rows), exclude)
    centre = sidelines["centre"]
    centre_skip = [centre["a"] * line["b"] + centre["b"] for line in horizontals.values()]
    for name in horizontals:
        horizontals[name] = refine_horizontal(mask, value_channel, name, horizontals[name]["b"], tuple(args.horizontal_columns), centre_skip)

    report = {"frame": args.frame, "width": width, "height": height, "horizontals": horizontals, "sidelines": sidelines, "intersections": {}}
    for hname, hline in horizontals.items():
        for sname, sline in sidelines.items():
            x, y = intersect(sline, hline)
            report["intersections"][f"{hname}/{sname}"] = {"x": round(x / width, 6), "y": round(y / height, 6), "px": [round(x, 1), round(y, 1)]}
    for line in list(horizontals.values()) + list(sidelines.values()):
        print(f"{line['name']:16s} samples={line['samples']:4d} rms={line['rms_px']:.2f}px slope={line['a']:+.5f} offset={line['b']:.2f}")
    for key, value in report["intersections"].items():
        print(f"{key:28s} px=({value['px'][0]:7.1f}, {value['px'][1]:6.1f})  norm=({value['x']:.4f}, {value['y']:.4f})")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)


if __name__ == "__main__":
    main()
