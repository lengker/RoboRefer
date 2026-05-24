#!/usr/bin/env python3
"""Create a minimal W&B Report from the markdown draft when W&B is installed."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=os.environ.get("WANDB_PROJECT", "roborefer-refspatial"))
    parser.add_argument("--entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--title", default="RoboRefer RefSpatial-Bench Reproduction")
    parser.add_argument("--draft", type=Path, default=Path(__file__).resolve().parents[1] / "reports/wandb_report_draft.md")
    args = parser.parse_args()

    if not args.entity:
        raise SystemExit("Set --entity or WANDB_ENTITY before creating a W&B Report.")

    try:
        import wandb_workspaces.reports.v2 as wr
    except Exception as exc:
        raise SystemExit(
            "wandb_workspaces is not installed. Install/upgrade wandb, then rerun this script. "
            f"Original import error: {exc}"
        ) from exc

    body = args.draft.read_text()
    report = wr.Report(project=args.project, entity=args.entity, title=args.title)
    report.blocks = [wr.MarkdownBlock(text=body)]
    report.save()
    print(f"Created report: {report.url}")


if __name__ == "__main__":
    main()
