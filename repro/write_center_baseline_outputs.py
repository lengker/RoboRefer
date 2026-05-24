#!/usr/bin/env python3
"""Write a trivial center-point baseline for checking the evaluation path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


TASKS = ["Location", "Placement", "Unseen"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-name", default="CenterPoint-Baseline")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for task in TASKS:
        questions = json.loads((args.benchmark_dir / task / "question.json").read_text())
        out_path = args.out_dir / f"{task}.jsonl"
        with out_path.open("w") as f:
            for question in questions:
                result = {
                    "question_id": question["id"],
                    "prompt": question["prompt"],
                    "object_name": question["object"],
                    "suffix": question["suffix"],
                    "instruction": f"{question['prompt']} {question['suffix']}",
                    "text": "[(0.5, 0.5)]",
                    "model_id": args.model_name,
                    "rgb_path": question["rgb_path"],
                    "mask_path": question["mask_path"],
                    "category": question["category"],
                    "step": question["step"],
                }
                f.write(json.dumps(result) + "\n")
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
