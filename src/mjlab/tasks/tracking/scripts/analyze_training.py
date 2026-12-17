"""Analyze TensorBoard logs from one mjlab training run.

The source training directory is read-only.
Analysis outputs are saved in a new timestamped directory.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
)


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")


def analyze_run(
    run_dir: Path,
    group: str,
    output_root: Path,
    task_name: str,
) -> Path:
    run_dir = run_dir.expanduser().resolve()

    if not run_dir.is_dir():
        raise FileNotFoundError(
            f"Training run directory not found: {run_dir}"
        )

    event_files = list(run_dir.glob("events.out.tfevents.*"))

    if not event_files:
        raise FileNotFoundError(
            f"No TensorBoard event files found in: {run_dir}"
        )

    print(f"[INFO] Training run: {run_dir}")
    print(f"[INFO] Event files: {len(event_files)}")

    accumulator = EventAccumulator(
        str(run_dir),
        size_guidance={"scalars": 0},
    )
    accumulator.Reload()

    scalar_tags = accumulator.Tags().get("scalars", [])

    if not scalar_tags:
        raise RuntimeError(
            "No scalar tags found in the TensorBoard event files."
        )

    tag_summaries: dict[str, Any] = {}
    scalar_rows: list[dict[str, Any]] = []

    for tag in scalar_tags:
        events = accumulator.Scalars(tag)

        if not events:
            continue

        values = np.asarray(
            [event.value for event in events],
            dtype=np.float64,
        )
        steps = np.asarray(
            [event.step for event in events],
            dtype=np.int64,
        )
        wall_times = np.asarray(
            [event.wall_time for event in events],
            dtype=np.float64,
        )

        finite_mask = np.isfinite(values)
        values = values[finite_mask]
        steps = steps[finite_mask]
        wall_times = wall_times[finite_mask]

        if len(values) == 0:
            continue

        summary = {
            "count": int(len(values)),
            "first_step": int(steps[0]),
            "last_step": int(steps[-1]),
            "first_value": float(values[0]),
            "last_value": float(values[-1]),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "wall_time_start": float(wall_times[0]),
            "wall_time_end": float(wall_times[-1]),
        }

        tag_summaries[tag] = summary

        scalar_rows.append({
            "tag": tag,
            **summary,
        })

    output_dir = (
        output_root
        / task_name
        / group
        / timestamp()
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    result = {
        "group": group,
        "training_run_dir": str(run_dir),
        "event_files": [str(x) for x in event_files],
        "num_scalar_tags": len(tag_summaries),
        "tag_summaries": tag_summaries,
    }

    with (output_dir / "training_stability.json").open("w") as f:
        json.dump(result, f, indent=2)

    with (output_dir / "scalar_summary.csv").open(
        "w", newline=""
    ) as f:
        if scalar_rows:
            writer = csv.DictWriter(
                f,
                fieldnames=list(scalar_rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(scalar_rows)

    # Save the complete scalar time series as well.
    with (output_dir / "scalar_timeseries.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["tag", "step", "wall_time", "value"])

        for tag in scalar_tags:
            for event in accumulator.Scalars(tag):
                writer.writerow([
                    tag,
                    event.step,
                    event.wall_time,
                    event.value,
                ])

    with (output_dir / "summary.txt").open("w") as f:
        f.write(f"Group: {group}\n")
        f.write(f"Training run: {run_dir}\n")
        f.write(f"Scalar tags: {len(tag_summaries)}\n\n")

        for tag, summary in tag_summaries.items():
            f.write(f"[{tag}]\n")
            f.write(
                f"steps: {summary['first_step']} -> "
                f"{summary['last_step']}\n"
            )
            f.write(
                f"value: {summary['first_value']:.6f} -> "
                f"{summary['last_value']:.6f}\n"
            )
            f.write(
                f"mean={summary['mean']:.6f}, "
                f"std={summary['std']:.6f}, "
                f"min={summary['min']:.6f}, "
                f"max={summary['max']:.6f}\n\n"
            )

    print(f"[INFO] Scalar tags analyzed: {len(tag_summaries)}")
    print(f"[INFO] Analysis saved to: {output_dir}")

    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir",
        required=True,
        help="One original logs/rsl_rl/g1_tracking/<timestamp> directory.",
    )
    parser.add_argument(
        "--group",
        required=True,
        choices=[
            "G0_clean",
            "G1_joint_state",
            "G2_body_pose",
            "G3_body_velocity",
        ],
    )
    parser.add_argument("--task-name", default="g1_tracking")
    parser.add_argument(
        "--output-root",
        default="logs/analysis",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    analyze_run(
        run_dir=Path(args.run_dir),
        group=args.group,
        output_root=Path(args.output_root),
        task_name=args.task_name,
    )