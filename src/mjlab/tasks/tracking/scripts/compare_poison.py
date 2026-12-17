"""Compare evaluation and training-analysis results across G0-G3."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any


GROUPS = [
    "G0_clean",
    "G1_joint_state",
    "G2_body_pose",
    "G3_body_velocity",
]


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")


def parse_group_path(items: list[str] | None) -> dict[str, Path]:
    result: dict[str, Path] = {}

    for item in items or []:
        if "=" not in item:
            raise ValueError(
                f"Invalid argument '{item}'. Expected GROUP=PATH."
            )

        group, path = item.split("=", 1)

        if group not in GROUPS:
            raise ValueError(f"Unknown group: {group}")

        result[group] = Path(path).expanduser().resolve()

    return result


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open() as f:
        return json.load(f)


def load_evaluation(path: Path) -> dict[str, Any]:
    return load_json(path / "evaluation.json")


def load_training(path: Path) -> dict[str, Any]:
    return load_json(path / "training_stability.json")


def compare_evaluations(
    evaluation_dirs: dict[str, Path],
    training_dirs: dict[str, Path],
    output_root: Path,
    task_name: str,
) -> Path:
    if not evaluation_dirs:
        raise ValueError("At least one --eval GROUP=PATH is required.")

    evaluation_data: dict[str, Any] = {}
    training_data: dict[str, Any] = {}

    for group, path in evaluation_dirs.items():
        evaluation_data[group] = load_evaluation(path)

    for group, path in training_dirs.items():
        training_data[group] = load_training(path)

    output_dir = (
        output_root
        / task_name
        / "comparison"
        / timestamp()
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    # Evaluation comparison table.
    evaluation_rows: list[dict[str, Any]] = []

    for group in GROUPS:
        if group not in evaluation_data:
            continue

        summary = evaluation_data[group]["summary"]

        row: dict[str, Any] = {
            "group": group,
            "num_episodes": summary.get("num_episodes"),
            "success_rate": summary.get("success_rate"),
            "fall_rate": summary.get("fall_rate"),
            "failure_termination_rate": summary.get(
                "failure_termination_rate"
            ),
            "mean_completion_progress": summary.get(
                "mean_completion_progress"
            ),
        }

        for metric_name, metric_values in summary.get(
            "metrics", {}
        ).items():
            row[f"{metric_name}_mean"] = metric_values.get("mean")
            row[f"{metric_name}_std"] = metric_values.get("std")
            row[f"{metric_name}_p95"] = metric_values.get("p95")

        evaluation_rows.append(row)

    if evaluation_rows:
        columns = list(
            dict.fromkeys(
                key
                for row in evaluation_rows
                for key in row.keys()
            )
        )

        with (output_dir / "evaluation_comparison.csv").open(
            "w", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(evaluation_rows)

    # Training stability comparison.
    training_rows: list[dict[str, Any]] = []

    all_tags = sorted({
        tag
        for data in training_data.values()
        for tag in data.get("tag_summaries", {}).keys()
    })

    for group in GROUPS:
        if group not in training_data:
            continue

        summaries = training_data[group].get(
            "tag_summaries", {}
        )

        for tag in all_tags:
            if tag not in summaries:
                continue

            values = summaries[tag]

            training_rows.append({
                "group": group,
                "tag": tag,
                "count": values.get("count"),
                "first_step": values.get("first_step"),
                "last_step": values.get("last_step"),
                "first_value": values.get("first_value"),
                "last_value": values.get("last_value"),
                "mean": values.get("mean"),
                "std": values.get("std"),
                "min": values.get("min"),
                "max": values.get("max"),
                "p95": values.get("p95"),
            })

    if training_rows:
        with (output_dir / "training_comparison.csv").open(
            "w", newline=""
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(training_rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(training_rows)

    result = {
        "task_name": task_name,
        "evaluation": {
            group: {
                "source_dir": str(evaluation_dirs[group]),
                "summary": evaluation_data[group]["summary"],
            }
            for group in evaluation_data
        },
        "training": {
            group: {
                "source_dir": str(training_dirs[group]),
                "num_scalar_tags": training_data[group].get(
                    "num_scalar_tags"
                ),
                "tag_summaries": training_data[group].get(
                    "tag_summaries"
                ),
            }
            for group in training_data
        },
    }

    with (output_dir / "comparison.json").open("w") as f:
        json.dump(result, f, indent=2)

    with (output_dir / "summary.txt").open("w") as f:
        f.write(f"Task: {task_name}\n\n")
        f.write("========== Evaluation Comparison ==========\n")

        for row in evaluation_rows:
            f.write(f"\n[{row['group']}]\n")
            f.write(
                f"success_rate: {row.get('success_rate')}\n"
            )
            f.write(
                f"fall_rate: {row.get('fall_rate')}\n"
            )
            f.write(
                "failure_termination_rate: "
                f"{row.get('failure_termination_rate')}\n"
            )
            f.write(
                "mean_completion_progress: "
                f"{row.get('mean_completion_progress')}\n"
            )

        f.write("\n========== Training Comparison ==========\n")

        for row in training_rows:
            f.write(
                f"{row['group']} | {row['tag']} | "
                f"mean={row['mean']} | std={row['std']} | "
                f"last={row['last_value']}\n"
            )

    print(f"[INFO] Comparison saved to: {output_dir}")
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--eval",
        action="append",
        default=[],
        help="Evaluation directory in GROUP=PATH format.",
    )
    parser.add_argument(
        "--training",
        action="append",
        default=[],
        help="Training analysis directory in GROUP=PATH format.",
    )
    parser.add_argument("--task-name", default="g1_tracking")
    parser.add_argument(
        "--output-root",
        default="logs/analysis",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    compare_evaluations(
        evaluation_dirs=parse_group_path(args.eval),
        training_dirs=parse_group_path(args.training),
        output_root=Path(args.output_root),
        task_name=args.task_name,
    )