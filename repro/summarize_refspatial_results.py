#!/usr/bin/env python3
"""Summarize RefSpatial-Bench answers into reproducible metrics files."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from PIL import Image


TASKS = ["Location", "Placement", "Unseen"]


def parse_tuple_points(text: str, width: int, height: int, is_absolute: bool = False) -> np.ndarray:
    text = "" if text is None else str(text)
    pattern = r"\(([-+]?\d+\.?\d*(?:,\s*[-+]?\d+\.?\d*)*?)\)"
    points: list[tuple[int, int]] = []

    for match in re.findall(pattern, text):
        values = [float(part.strip()) for part in match.split(",")]
        if len(values) == 2:
            x, y = values
            if not is_absolute and ("." in match or (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0)):
                x = int(x * width)
                y = int(y * height)
            points.append((int(x), int(y)))
        elif len(values) == 4:
            x0, y0, x1, y1 = values
            if not is_absolute:
                x0, y0 = int(x0 * width), int(y0 * height)
                x1, y1 = int(x1 * width), int(y1 * height)
            x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.where(np.ones((y1 - y0, x1 - x0), dtype=np.uint8))
            points.extend(list(zip((xx + x0).tolist(), (yy + y0).tolist())))

    return np.array(points, dtype=np.int64)


def parse_xml_points(text: str, width: int, height: int) -> np.ndarray:
    text = "" if text is None else str(text)
    pattern = re.compile(r'(x\d+)="(-?\d+\.?\d*)"\s+(y\d+)="(-?\d+\.?\d*)"')
    points = [
        (int(float(x) / 100 * width), int(float(y) / 100 * height))
        for _, x, _, y in pattern.findall(text)
    ]
    return np.array(points, dtype=np.int64)


def parse_json_points(text: str, width: int, height: int) -> np.ndarray:
    text = "" if text is None else str(text)
    match = re.search(r"```(?:\w+)?\n(.*?)```", text, re.DOTALL)
    if not match:
        return np.empty((0, 2), dtype=np.int64)
    try:
        data = json.loads(match.group(1).strip())
    except json.JSONDecodeError:
        return np.empty((0, 2), dtype=np.int64)
    points = []
    for item in data:
        if isinstance(item, dict) and isinstance(item.get("point"), list) and len(item["point"]) == 2:
            y_norm, x_norm = item["point"]
            points.append((int(float(x_norm) / 1000 * width), int(float(y_norm) / 1000 * height)))
    return np.array(points, dtype=np.int64)


def choose_parser(model_name: str, parser: str) -> Callable[[str, int, int], np.ndarray]:
    if parser == "roborefer":
        return lambda text, w, h: parse_tuple_points(text, w, h, is_absolute=False)
    if parser == "absolute":
        return lambda text, w, h: parse_tuple_points(text, w, h, is_absolute=True)
    if parser == "xml":
        return parse_xml_points
    if parser == "json":
        return parse_json_points

    if any(key in model_name for key in ["RoboPoint", "Claude", "GPT4O", "RoboRefer", "CenterPoint"]):
        return lambda text, w, h: parse_tuple_points(text, w, h, is_absolute=False)
    if any(key in model_name for key in ["RoboBrain", "Qwen"]):
        return lambda text, w, h: parse_tuple_points(text, w, h, is_absolute=True)
    if "Molmo" in model_name:
        return parse_xml_points
    if "Gemini" in model_name:
        return parse_json_points
    return lambda text, w, h: parse_tuple_points(text, w, h, is_absolute=False)


def task_list(raw: Iterable[str]) -> list[str]:
    values = list(raw)
    if values == ["all"]:
        return TASKS
    return values


def mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def load_mask(mask_path: Path) -> np.ndarray:
    mask = np.array(Image.open(mask_path)) / 255.0
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return (mask > 0).astype(np.uint8)


def compute_accuracy(mask: np.ndarray, points: np.ndarray) -> float:
    if len(points) == 0:
        return 0.0
    in_range = (
        (points[:, 0] >= 0)
        & (points[:, 0] < mask.shape[1])
        & (points[:, 1] >= 0)
        & (points[:, 1] < mask.shape[0])
    )
    hits = np.zeros(points.shape[0], dtype=np.float32)
    valid = points[in_range]
    if len(valid) > 0:
        hits[in_range] = mask[valid[:, 1], valid[:, 0]]
    return float(hits.mean())


def summarize_task(
    benchmark_dir: Path,
    answers_path: Path,
    task: str,
    parse_func: Callable[[str, int, int], np.ndarray],
) -> tuple[dict, list[dict]]:
    answers = [json.loads(line) for line in answers_path.read_text().splitlines() if line.strip()]
    rows = []
    scores: list[float] = []
    parse_failures = 0
    by_step: dict[str, list[float]] = defaultdict(list)
    by_category: dict[str, list[float]] = defaultdict(list)

    for answer in answers:
        mask_path = benchmark_dir / task / answer["mask_path"]
        mask = load_mask(mask_path)
        parse_ok = True
        try:
            points = parse_func(answer.get("text"), mask.shape[1], mask.shape[0])
        except Exception as exc:
            points = np.empty((0, 2), dtype=np.int64)
            answer["parse_error"] = str(exc)
            parse_ok = False
        if len(points) == 0:
            parse_ok = False
        score = compute_accuracy(mask, points)
        if not parse_ok:
            parse_failures += 1
        scores.append(score)
        by_step[str(answer.get("step", "unknown"))].append(score)
        by_category[str(answer.get("category", "unknown"))].append(score)
        row = {
            "task": task,
            "question_id": answer.get("question_id"),
            "accuracy": score,
            "parse_ok": parse_ok,
            "point_count": int(len(points)),
            "step": answer.get("step"),
            "category": answer.get("category"),
            "prompt": answer.get("prompt"),
            "object_name": answer.get("object_name"),
            "text": answer.get("text"),
            "rgb_path": str(benchmark_dir / task / answer["rgb_path"]),
            "mask_path": str(mask_path),
        }
        rows.append(row)

    summary = {
        "accuracy": mean(scores),
        "num_answers": len(answers),
        "parse_failures": parse_failures,
        "by_step": {step: {"accuracy": mean(vals), "n": len(vals)} for step, vals in sorted(by_step.items())},
        "by_category": {
            cat: {"accuracy": mean(vals), "n": len(vals)}
            for cat, vals in sorted(by_category.items())
        },
    }
    return summary, rows


def write_metrics_csv(path: Path, summary: dict) -> None:
    rows = []
    for task, task_summary in summary["tasks"].items():
        rows.append(["task", task, "all", task_summary["accuracy"], task_summary["num_answers"]])
        for step, vals in task_summary["by_step"].items():
            rows.append(["step", task, step, vals["accuracy"], vals["n"]])
        for category, vals in task_summary["by_category"].items():
            rows.append(["category", task, category, vals["accuracy"], vals["n"]])
    rows.append(["overall", "all", "all", summary["overall"]["accuracy"], summary["overall"]["num_answers"]])

    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["level", "task", "subset", "accuracy", "n"])
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--answers-dir", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--task-name", nargs="+", default=["all"])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--parser", choices=["auto", "roborefer", "absolute", "xml", "json"], default="auto")
    args = parser.parse_args()

    parse_func = choose_parser(args.model_name, args.parser)
    tasks = task_list(args.task_name)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    summary = {
        "model_name": args.model_name,
        "parser": args.parser,
        "benchmark_dir": str(args.benchmark_dir),
        "answers_dir": str(args.answers_dir),
        "tasks": {},
    }

    for task in tasks:
        answers_path = args.answers_dir / args.model_name / f"{task}.jsonl"
        if not answers_path.exists():
            raise FileNotFoundError(f"Missing answers file: {answers_path}")
        task_summary, rows = summarize_task(args.benchmark_dir, answers_path, task, parse_func)
        summary["tasks"][task] = task_summary
        all_rows.extend(rows)

    weighted_total = sum(item["num_answers"] for item in summary["tasks"].values())
    weighted_score = sum(item["accuracy"] * item["num_answers"] for item in summary["tasks"].values())
    summary["overall"] = {
        "accuracy": weighted_score / weighted_total if weighted_total else 0.0,
        "num_answers": weighted_total,
    }

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    write_metrics_csv(args.out_dir / "metrics.csv", summary)
    with (args.out_dir / "cases.jsonl").open("w") as f:
        for row in all_rows:
            f.write(json.dumps(row) + "\n")

    print("RefSpatial-Bench summary")
    print(f"model: {args.model_name}")
    for task, item in summary["tasks"].items():
        print(f"{task:10s} accuracy={item['accuracy']:.4f} n={item['num_answers']} parse_failures={item['parse_failures']}")
    print(f"{'overall':10s} accuracy={summary['overall']['accuracy']:.4f} n={summary['overall']['num_answers']}")
    print(f"wrote: {args.out_dir}")


if __name__ == "__main__":
    main()
