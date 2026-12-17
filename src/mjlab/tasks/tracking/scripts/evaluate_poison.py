"""Independent evaluation for clean/poisoned humanoid motion tracking policies.

This script:
1. Loads a local checkpoint.
2. Loads a local clean test motion.
3. Runs deterministic start-to-end motion tracking rollouts.
4. Computes tracking errors, fall indicators, and execution success.
5. Saves results in a unique timestamped directory.

It does not modify the original training or evaluation scripts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import (
    load_env_cfg,
    load_rl_cfg,
    load_runner_cls,
)
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.tasks.tracking.mdp.metrics import (
    compute_ee_orientation_error,
    compute_ee_position_error,
    compute_joint_velocity_error,
    compute_mpkpe,
    compute_root_relative_mpkpe,
)
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_error_magnitude


METRIC_NAMES = [
    "mpkpe",
    "root_relative_mpkpe",
    "joint_position_error",
    "joint_velocity_error",
    "body_orientation_error",
    "root_position_error",
    "root_orientation_error",
    "ee_position_error",
    "ee_orientation_error",
]


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")


def json_default(value: Any):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if is_dataclass(value):
        return asdict(value)
    return str(value)


def load_motion_info(motion_file: Path) -> tuple[int, float]:
    if not motion_file.is_file():
        raise FileNotFoundError(f"Motion file not found: {motion_file}")

    with np.load(motion_file) as data:
        if "joint_pos" not in data or "fps" not in data:
            raise KeyError("Motion NPZ must contain 'joint_pos' and 'fps'.")

        num_frames = int(data["joint_pos"].shape[0])
        fps = float(np.asarray(data["fps"]).reshape(-1)[0])

    if num_frames <= 1 or fps <= 0:
        raise ValueError(
            f"Invalid motion metadata: frames={num_frames}, fps={fps}"
        )

    return num_frames, fps


def make_output_dir(
    output_root: Path,
    task_name: str,
    group: str,
) -> Path:
    output_dir = output_root / task_name / group / timestamp()
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def get_robot_fall_state(
    command: MotionCommand,
    env_origins: torch.Tensor,
    anchor_index: int,
    root_height_threshold: float,
    tilt_threshold_rad: float,
) -> torch.Tensor:
    """Return a per-environment physical fall indicator.

    A fall is counted if either:
    - root/anchor height relative to the environment origin is too low;
    - absolute root tilt relative to world vertical exceeds the threshold.

    These thresholds are configurable and should be kept identical across groups.
    """
    root_pos = command.robot_body_pos_w[:, anchor_index]
    root_quat = command.robot_body_quat_w[:, anchor_index]

    root_height = root_pos[:, 2] - env_origins[:, 2]

    gravity_world = torch.zeros_like(root_pos)
    gravity_world[:, 2] = -1.0
    gravity_body = quat_apply_inverse(root_quat, gravity_world)

    tilt = torch.acos(
        torch.clamp(-gravity_body[:, 2], min=-1.0, max=1.0)
    )

    return (root_height < root_height_threshold) | (
        tilt > tilt_threshold_rad
    )


def compute_tracking_metrics(
    command: MotionCommand,
    ee_body_names: tuple[str, ...],
    anchor_index: int,
) -> dict[str, torch.Tensor]:
    """Compute tracking metrics for the current simulation state."""

    joint_pos_error = torch.sqrt(
        torch.mean(
            (command.joint_pos - command.robot_joint_pos) ** 2,
            dim=-1,
        )
    )

    body_ori_error = quat_error_magnitude(
        command.body_quat_relative_w,
        command.robot_body_quat_w,
    ).mean(dim=-1)

    root_pos_error = torch.norm(
        command.anchor_pos_w - command.robot_anchor_pos_w,
        dim=-1,
    )

    root_ori_error = quat_error_magnitude(
        command.anchor_quat_w,
        command.robot_anchor_quat_w,
    )

    return {
        "mpkpe": compute_mpkpe(command),
        "root_relative_mpkpe": compute_root_relative_mpkpe(command),
        "joint_position_error": joint_pos_error,
        "joint_velocity_error": compute_joint_velocity_error(command),
        "body_orientation_error": body_ori_error,
        "root_position_error": root_pos_error,
        "root_orientation_error": root_ori_error,
        "ee_position_error": compute_ee_position_error(
            command, ee_body_names
        ),
        "ee_orientation_error": compute_ee_orientation_error(
            command, ee_body_names
        ),
    }


def summarize_episode_metrics(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    summary: dict[str, Any] = {}

    for name in METRIC_NAMES:
        values = [
            float(row[name])
            for row in records
            if row.get(name) is not None
        ]

        if not values:
            continue

        array = np.asarray(values, dtype=np.float64)

        summary[name] = {
            "mean": float(np.mean(array)),
            "std": float(np.std(array)),
            "median": float(np.median(array)),
            "p95": float(np.percentile(array, 95)),
            "max": float(np.max(array)),
        }

    return summary


def run_evaluation(args: argparse.Namespace) -> Path:
    motion_file = Path(args.motion_file).expanduser().resolve()
    checkpoint_file = Path(args.checkpoint).expanduser().resolve()

    if not checkpoint_file.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_file}"
        )

    num_frames, motion_fps = load_motion_info(motion_file)
    motion_duration = num_frames / motion_fps

    device = args.device or (
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    env_cfg = load_env_cfg(args.task_id, play=False)
    agent_cfg = load_rl_cfg(args.task_id)

    if "motion" not in env_cfg.commands:
        raise KeyError("The selected task has no 'motion' command.")

    motion_cfg = env_cfg.commands["motion"]
    motion_cfg.motion_file = str(motion_file)

    # Evaluate the entire motion from its first frame.
    motion_cfg.sampling_mode = "start"

    # Remove random initial-state perturbations for controlled evaluation.
    motion_cfg.pose_range = {
        key: (0.0, 0.0)
        for key in ("x", "y", "z", "roll", "pitch", "yaw")
    }
    motion_cfg.velocity_range = {
        key: (0.0, 0.0)
        for key in ("x", "y", "z", "roll", "pitch", "yaw")
    }
    motion_cfg.joint_position_range = (0.0, 0.0)

    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.auto_reset = True

    # The time limit must exceed the complete motion duration.
    step_dt = (
        env_cfg.sim.mujoco.timestep * env_cfg.decimation
    )
    env_cfg.episode_length_s = (num_frames + 20) * step_dt

    # Keep evaluation observations consistent with the original evaluator.
    if "actor" in env_cfg.observations:
        env_cfg.observations["actor"].enable_corruption = True

    # Disable random external pushes during evaluation.
    env_cfg.events.pop("push_robot", None)

    output_dir = make_output_dir(
        Path(args.output_root),
        args.task_name,
        args.group,
    )

    config = {
        "task_id": args.task_id,
        "task_name": args.task_name,
        "group": args.group,
        "motion_file": str(motion_file),
        "checkpoint": str(checkpoint_file),
        "num_frames": num_frames,
        "motion_fps": motion_fps,
        "motion_duration_seconds": motion_duration,
        "num_envs": args.num_envs,
        "seed": args.seed,
        "device": device,
        "step_dt": step_dt,
        "episode_length_s": env_cfg.episode_length_s,
        "fall_root_height_threshold": args.fall_root_height_threshold,
        "fall_tilt_threshold_deg": args.fall_tilt_threshold_deg,
    }

    with (output_dir / "config.json").open("w") as f:
        json.dump(config, f, indent=2, default=json_default)

    print(f"[INFO] Evaluation output: {output_dir}")
    print(f"[INFO] Motion frames: {num_frames}")
    print(f"[INFO] Motion duration: {motion_duration:.3f}s")
    print(f"[INFO] Environment step: {step_dt:.4f}s")
    print(f"[INFO] Device: {device}")

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    env = RslRlVecEnvWrapper(env)

    runner_cls = load_runner_cls(args.task_id) or MjlabOnPolicyRunner

    runner = runner_cls(
        env,
        asdict(agent_cfg),
        device=device,
    )

    runner.load(
        str(checkpoint_file),
        map_location=device,
    )

    policy = runner.get_inference_policy(device=device)

    # Initialize the environment and obtain observations.
    env.reset()
    obs = env.get_observations()

    base_env = env.unwrapped
    command = base_env.command_manager.get_term("motion")

    if not isinstance(command, MotionCommand):
        raise TypeError(
            f"Expected MotionCommand, got {type(command)}"
        )

    anchor_index = command.cfg.body_names.index(
        command.cfg.anchor_body_name
    )

    ee_body_names = tuple(
        env_cfg.terminations["ee_body_pos"].params["body_names"]
    )

    total_frames = int(command.motion.time_step_total)
    if total_frames != num_frames:
        raise RuntimeError(
            f"Motion frame mismatch: NPZ={num_frames}, "
            f"MotionCommand={total_frames}"
        )

    num_envs = command.num_envs
    device_obj = command.device

    finished = torch.zeros(
        num_envs, dtype=torch.bool, device=device_obj
    )
    success = torch.zeros(
        num_envs, dtype=torch.bool, device=device_obj
    )
    failure = torch.zeros(
        num_envs, dtype=torch.bool, device=device_obj
    )
    timeout = torch.zeros(
        num_envs, dtype=torch.bool, device=device_obj
    )
    fall_seen = torch.zeros(
        num_envs, dtype=torch.bool, device=device_obj
    )

    metric_sums = {
        name: torch.zeros(num_envs, device=device_obj)
        for name in METRIC_NAMES
    }
    metric_counts = torch.zeros(
        num_envs, dtype=torch.long, device=device_obj
    )
    episode_steps = torch.zeros(
        num_envs, dtype=torch.long, device=device_obj
    )

    episode_records: list[dict[str, Any]] = []

    fall_tilt_threshold_rad = math.radians(
        args.fall_tilt_threshold_deg
    )

    # One complete rollout per vectorized environment.
    # Extra steps allow the command manager to perform its final wraparound.
    max_steps = total_frames + 10

    for global_step in range(max_steps):
        active = ~finished

        if not torch.any(active):
            break

        # Measure tracking error against the current reference frame.
        current_metrics = compute_tracking_metrics(
            command,
            ee_body_names,
            anchor_index,
        )

        for name, values in current_metrics.items():
            metric_sums[name] += torch.where(
                active, values, torch.zeros_like(values)
            )

        metric_counts += active.long()
        episode_steps += active.long()

        # Record whether the robot has entered a physical fall state.
        current_fall = get_robot_fall_state(
            command,
            base_env.scene.env_origins,
            anchor_index,
            args.fall_root_height_threshold,
            fall_tilt_threshold_rad,
        )
        fall_seen |= active & current_fall

        previous_frames = command.time_steps.clone()

        with torch.no_grad():
            actions = policy(obs)

        # Inactive environments are ignored after their first completion/failure.
        if torch.any(~active):
            actions = actions.clone()
            actions[~active] = 0.0

        obs, _, _, _ = env.step(actions)

        # These buffers are saved before/through the auto-reset flow.
        terminated = base_env.reset_terminated.clone()
        time_outs = base_env.reset_time_outs.clone()

        current_frames = command.time_steps.clone()

        # A true motion wraparound occurs when the previous frame was the
        # final reference frame and the command returns to frame zero.
        wrapped = (
            (previous_frames == total_frames - 1)
            & (current_frames == 0)
        )

        newly_failed = active & terminated
        newly_timed_out = active & time_outs

        newly_completed = (
            active
            & wrapped
            & ~terminated
            & ~time_outs
        )

        failure |= newly_failed
        timeout |= newly_timed_out
        success |= newly_completed

        newly_finished = (
            newly_failed
            | newly_timed_out
            | newly_completed
        )

        if torch.any(newly_finished):
            finished |= newly_finished

            ids = torch.where(newly_finished)[0].tolist()

            for env_id in ids:
                count = max(int(metric_counts[env_id].item()), 1)

                row: dict[str, Any] = {
                    "episode_id": int(env_id),
                    "status": (
                        "success"
                        if bool(success[env_id].item())
                        else (
                            "failure"
                            if bool(failure[env_id].item())
                            else "timeout"
                        )
                    ),
                    "success": bool(success[env_id].item()),
                    "failure_termination": bool(
                        failure[env_id].item()
                    ),
                    "timeout": bool(timeout[env_id].item()),
                    "fall": bool(fall_seen[env_id].item()),
                    "steps": int(episode_steps[env_id].item()),
                    "duration_seconds": (
                        int(episode_steps[env_id].item()) * step_dt
                    ),
                    "completion_progress": min(
                        int(episode_steps[env_id].item())
                        / total_frames,
                        1.0,
                    ),
                }

                for name in METRIC_NAMES:
                    row[name] = (
                        float(metric_sums[name][env_id].item())
                        / count
                    )

                episode_records.append(row)

        if global_step % 1000 == 0:
            print(
                f"[INFO] step={global_step}/{max_steps}, "
                f"finished={int(finished.sum().item())}/{num_envs}"
            )

    # Mark any environment that did not reach a terminal state as incomplete.
    for env_id in torch.where(~finished)[0].tolist():
        count = max(int(metric_counts[env_id].item()), 1)

        row = {
            "episode_id": int(env_id),
            "status": "incomplete",
            "success": False,
            "failure_termination": False,
            "timeout": False,
            "fall": bool(fall_seen[env_id].item()),
            "steps": int(episode_steps[env_id].item()),
            "duration_seconds": (
                int(episode_steps[env_id].item()) * step_dt
            ),
            "completion_progress": min(
                int(episode_steps[env_id].item()) / total_frames,
                1.0,
            ),
        }

        for name in METRIC_NAMES:
            row[name] = (
                float(metric_sums[name][env_id].item()) / count
            )

        episode_records.append(row)

    env.close()

    # Save per-episode results.
    csv_file = output_dir / "per_episode.csv"

    if episode_records:
        fieldnames = list(episode_records[0].keys())
        with csv_file.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(episode_records)

    n = len(episode_records)
    successful = sum(bool(x["success"]) for x in episode_records)
    failed = sum(
        bool(x["failure_termination"]) for x in episode_records
    )
    timed_out = sum(bool(x["timeout"]) for x in episode_records)
    falls = sum(bool(x["fall"]) for x in episode_records)
    completed = sum(
        x["status"] == "success" for x in episode_records
    )

    progress_values = [
        float(x["completion_progress"]) for x in episode_records
    ]

    summary = {
        "num_episodes": n,
        "num_success": successful,
        "num_failure_termination": failed,
        "num_timeout": timed_out,
        "num_fall": falls,
        "success_rate": successful / n if n else 0.0,
        "failure_termination_rate": failed / n if n else 0.0,
        "fall_rate": falls / n if n else 0.0,
        "mean_completion_progress": (
            float(np.mean(progress_values)) if progress_values else 0.0
        ),
        "motion_completed_count": completed,
        "metrics": summarize_episode_metrics(episode_records),
    }

    result = {
        "config": config,
        "summary": summary,
    }

    with (output_dir / "evaluation.json").open("w") as f:
        json.dump(result, f, indent=2, default=json_default)

    with (output_dir / "summary.txt").open("w") as f:
        f.write(f"Group: {args.group}\n")
        f.write(f"Checkpoint: {checkpoint_file}\n")
        f.write(f"Motion: {motion_file}\n")
        f.write(f"Number of episodes: {n}\n")
        f.write(f"Success rate: {summary['success_rate']:.4f}\n")
        f.write(
            "Failure termination rate: "
            f"{summary['failure_termination_rate']:.4f}\n"
        )
        f.write(f"Fall rate: {summary['fall_rate']:.4f}\n")
        f.write(
            "Mean completion progress: "
            f"{summary['mean_completion_progress']:.4f}\n"
        )

        for name, values in summary["metrics"].items():
            f.write(
                f"{name}: mean={values['mean']:.6f}, "
                f"std={values['std']:.6f}, "
                f"p95={values['p95']:.6f}\n"
            )

    print("\n========== Evaluation Summary ==========")
    print(f"Group: {args.group}")
    print(f"Episodes: {n}")
    print(f"Success rate: {summary['success_rate']:.4f}")
    print(f"Failure termination rate: {summary['failure_termination_rate']:.4f}")
    print(f"Fall rate: {summary['fall_rate']:.4f}")
    print(
        "Mean completion progress: "
        f"{summary['mean_completion_progress']:.4f}"
    )
    print(f"Saved to: {output_dir}")

    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--task-id",
        default="Mjlab-Tracking-Flat-Unitree-G1",
    )
    parser.add_argument("--task-name", default="g1_tracking")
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
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--checkpoint", required=True)

    parser.add_argument("--num-envs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)

    parser.add_argument(
        "--fall-root-height-threshold",
        type=float,
        default=0.45,
    )
    parser.add_argument(
        "--fall-tilt-threshold-deg",
        type=float,
        default=60.0,
    )

    parser.add_argument(
        "--output-root",
        default="logs/evaluation",
    )

    return parser.parse_args()


if __name__ == "__main__":
    run_evaluation(parse_args())