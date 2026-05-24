#!/usr/bin/env python3
"""Run RefSpatial-Bench while passing decoding settings to a decoding-aware API."""

from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path

import requests


TASKS = ["Location", "Placement", "Unseen"]


def encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def get_prompt(model_name: str, object_name: str, prompt: str, suffix: str) -> str:
    if "Molmo" in model_name:
        return f"Locate several points of {object_name}."
    if "RoboBrain" in model_name:
        return f"{prompt} Please provide its 2D coordinates."
    if "Gemini" in model_name:
        return f"Locate one point of {object_name}."
    if "Qwen" in model_name:
        return f"Locate {object_name} in this image and output the point coordinates in JSON format."
    return f"{prompt} {suffix}"


def query_server(
    image_paths: list[Path],
    prompt: str,
    url: str,
    enable_depth: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    retry: int = 3,
) -> str | None:
    payload = {
        "image_url": [encode_image(path) for path in image_paths],
        "depth_url": [],
        "enable_depth": enable_depth,
        "text": prompt,
        "temperature": temperature,
        "top_p": top_p,
        "max_new_tokens": max_new_tokens,
    }
    endpoint = url.rstrip("/") + "/query_decoding"
    for attempt in range(1, retry + 1):
        try:
            response = requests.post(endpoint, json=payload, timeout=180)
            if response.status_code == 200:
                return response.json()["answer"]
            print(f"warning: attempt {attempt} status={response.status_code} body={response.text[:200]}")
        except requests.RequestException as exc:
            print(f"warning: attempt {attempt} failed: {exc}")
        time.sleep(1)
    return None


def task_list(values: list[str]) -> list[str]:
    return TASKS if values == ["all"] else values


def eval_task(args, task: str) -> None:
    task_dir = args.benchmark_dir / task
    questions = json.loads((task_dir / "question.json").read_text())
    if args.limit:
        questions = questions[: args.limit]

    output_dir = args.output_dir / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{task}.jsonl"
    if output_path.exists() and not args.overwrite:
        print(f"{output_path} exists; use --overwrite to rerun")
        return

    enable_depth = int("Depth" in args.model_name)
    with output_path.open("w") as f:
        for idx, question in enumerate(questions, 1):
            image_paths = [task_dir / question["rgb_path"]]
            instruction = get_prompt(args.model_name, question["object"], question["prompt"], question["suffix"])
            answer = query_server(
                image_paths,
                instruction,
                args.url,
                enable_depth,
                args.temperature,
                args.top_p,
                args.max_new_tokens,
            )
            result = {
                "question_id": question["id"],
                "prompt": question["prompt"],
                "object_name": question["object"],
                "suffix": question["suffix"],
                "instruction": instruction,
                "text": answer,
                "model_id": args.run_name,
                "rgb_path": question["rgb_path"],
                "mask_path": question["mask_path"],
                "category": question["category"],
                "step": question["step"],
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_new_tokens": args.max_new_tokens,
            }
            f.write(json.dumps(result) + "\n")
            f.flush()
            print(f"{task} {idx}/{len(questions)}: {answer}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", default="RoboRefer-2B-SFT-Depth")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--task-name", nargs="+", default=["all"])
    parser.add_argument("--url", default="http://127.0.0.1:25547")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for task in task_list(args.task_name):
        eval_task(args, task)


if __name__ == "__main__":
    main()
