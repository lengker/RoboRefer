#!/usr/bin/env python3
"""Draw prediction points on benchmark images for qualitative review."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def parse_tuple_points(text: str, width: int, height: int) -> np.ndarray:
    text = "" if text is None else str(text)
    pattern = r"\(([-+]?\d+\.?\d*(?:,\s*[-+]?\d+\.?\d*)*?)\)"
    points: list[tuple[int, int]] = []
    for match in re.findall(pattern, text):
        values = [float(part.strip()) for part in match.split(",")]
        if len(values) != 2:
            continue
        x, y = values
        if "." in match or (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            x, y = int(x * width), int(y * height)
        points.append((int(x), int(y)))
    return np.array(points, dtype=np.int64)


def load_mask(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("L")) > 0


def draw_point(image: np.ndarray, x: int, y: int, color: tuple[int, int, int], radius: int = 10) -> None:
    cv2.circle(image, (x, y), radius + 2, (255, 255, 255), thickness=-1)
    cv2.circle(image, (x, y), radius, color, thickness=-1)


def render_case(row: dict) -> np.ndarray:
    rgb = cv2.imread(row["rgb_path"])
    if rgb is None:
        raise FileNotFoundError(row["rgb_path"])
    mask = load_mask(Path(row["mask_path"]))
    h, w = rgb.shape[:2]

    overlay = rgb.copy()
    overlay[mask] = (0.7 * overlay[mask] + 0.3 * np.array([0, 200, 0])).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 220, 0), 2)

    point_color = (0, 80, 255) if row["accuracy"] == 0 else (0, 200, 0)
    for x, y in parse_tuple_points(row.get("text"), w, h):
        draw_point(overlay, int(x), int(y), point_color)

    label = "FAIL" if row["accuracy"] == 0 else "OK"
    header = f"{label} | {row['task']} Q{row['question_id']} step={row.get('step')} | {row.get('prompt', '')[:90]}"
    pred = f"pred: {row.get('text', '')[:80]}"
    canvas = np.full((h + 70, w, 3), 255, dtype=np.uint8)
    canvas[:h] = overlay
    cv2.putText(canvas, header, (8, h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(canvas, pred, (8, h + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 80, 200), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["fail", "success", "both"], default="fail")
    parser.add_argument("--max-cases", type=int, default=12)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.cases_jsonl.read_text().splitlines() if line.strip()]
    if args.mode == "fail":
        selected = [r for r in rows if r["accuracy"] == 0]
    elif args.mode == "success":
        selected = [r for r in rows if r["accuracy"] == 1]
    else:
        failures = [r for r in rows if r["accuracy"] == 0][: args.max_cases // 2]
        successes = [r for r in rows if r["accuracy"] == 1][: args.max_cases - len(failures)]
        selected = failures + successes

    selected = selected[: args.max_cases]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for row in selected:
        out_path = args.out_dir / f"{row['task']}_Q{row['question_id']}_{'fail' if row['accuracy'] == 0 else 'ok'}.png"
        cv2.imwrite(str(out_path), render_case(row))
        print(out_path)


if __name__ == "__main__":
    main()
