#!/usr/bin/env python3
"""Log RefSpatial-Bench summaries and qualitative cases to W&B."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def flatten_metrics(summary: dict) -> dict[str, float]:
    metrics: dict[str, float] = {
        "eval/overall/accuracy": summary["overall"]["accuracy"],
        "eval/overall/n": summary["overall"]["num_answers"],
    }
    for task, item in summary["tasks"].items():
        metrics[f"eval/{task}/accuracy"] = item["accuracy"]
        metrics[f"eval/{task}/n"] = item["num_answers"]
        metrics[f"eval/{task}/parse_failures"] = item["parse_failures"]
        for step, vals in item["by_step"].items():
            metrics[f"eval/{task}/step_{step}/accuracy"] = vals["accuracy"]
    return metrics


def summary_table(summary: dict, wandb):
    table = wandb.Table(columns=["level", "task", "subset", "accuracy", "n"])
    for task, item in summary["tasks"].items():
        table.add_data("task", task, "all", item["accuracy"], item["num_answers"])
        for step, vals in item["by_step"].items():
            table.add_data("step", task, step, vals["accuracy"], vals["n"])
        for category, vals in item["by_category"].items():
            table.add_data("category", task, category, vals["accuracy"], vals["n"])
    table.add_data("overall", "all", "all", summary["overall"]["accuracy"], summary["overall"]["num_answers"])
    return table


def cases_table(cases_path: Path, wandb, max_cases: int):
    rows = [json.loads(line) for line in cases_path.read_text().splitlines() if line.strip()]
    failures = sorted(rows, key=lambda item: item["accuracy"])[: max_cases // 2]
    successes = sorted(rows, key=lambda item: item["accuracy"], reverse=True)[: max_cases - len(failures)]
    selected = failures + successes

    table = wandb.Table(
        columns=[
            "task",
            "question_id",
            "accuracy",
            "parse_ok",
            "step",
            "prompt",
            "prediction",
            "image",
            "mask",
        ]
    )
    for row in selected:
        image = wandb.Image(row["rgb_path"]) if Path(row["rgb_path"]).exists() else None
        mask = wandb.Image(row["mask_path"]) if Path(row["mask_path"]).exists() else None
        table.add_data(
            row["task"],
            row["question_id"],
            row["accuracy"],
            row["parse_ok"],
            row["step"],
            row["prompt"],
            row["text"],
            image,
            mask,
        )
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--cases-jsonl", type=Path, required=True)
    parser.add_argument("--project", default="roborefer-refspatial")
    parser.add_argument("--entity", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--group", default=None)
    parser.add_argument("--max-cases", type=int, default=24)
    parser.add_argument("--mode", choices=["online", "offline", "disabled"], default=None)
    args = parser.parse_args()

    import wandb

    summary = json.loads(args.summary_json.read_text())
    run = wandb.init(
        project=args.project,
        entity=args.entity,
        name=args.run_name or f"{summary['model_name']}-refspatial",
        group=args.group,
        mode=args.mode,
        config={
            "model_name": summary["model_name"],
            "benchmark_dir": summary["benchmark_dir"],
            "answers_dir": summary["answers_dir"],
            "parser": summary["parser"],
        },
    )
    wandb.log(flatten_metrics(summary))
    wandb.log(
        {
            "eval/summary_table": summary_table(summary, wandb),
            "eval/qualitative_cases": cases_table(args.cases_jsonl, wandb, args.max_cases),
        }
    )

    artifact = wandb.Artifact(f"{summary['model_name']}-refspatial-summary", type="evaluation")
    artifact.add_file(str(args.summary_json))
    artifact.add_file(str(args.cases_jsonl))
    metrics_csv = args.summary_json.parent / "metrics.csv"
    if metrics_csv.exists():
        artifact.add_file(str(metrics_csv))
    run.log_artifact(artifact)
    run.finish()


if __name__ == "__main__":
    main()
