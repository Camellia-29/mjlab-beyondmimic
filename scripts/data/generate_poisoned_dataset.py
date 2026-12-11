
#!/usr/bin/env python3
"""Create a temporal-block frame-level poisoned motion NPZ.

This script performs frame-level poisoning by selecting multiple
non-overlapping contiguous temporal blocks within a single motion clip.

It does NOT implement Clip-level poisoning.
The input NPZ is treated as one motion clip.

Supported poisoning modes:
- joint_state: joint_pos + joint_vel
- body_pose: body_pos_w + body_quat_w
- body_velocity: body_lin_vel_w + body_ang_vel_w
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


REQUIRED_FIELDS = (
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
)


# ============================================================
# 1. Load and validate NPZ
# ============================================================

def load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Input NPZ not found: {path}")

    with np.load(path, allow_pickle=False) as archive:
        data = {
            key: np.array(archive[key], copy=True)
            for key in archive.files
        }

    missing = [
        key for key in REQUIRED_FIELDS
        if key not in data
    ]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    for key in REQUIRED_FIELDS:
        if not np.issubdtype(data[key].dtype, np.number):
            raise ValueError(f"{key} must be numeric")

        if not np.isfinite(data[key]).all():
            raise ValueError(f"{key} contains NaN/Inf")

    jp = data["joint_pos"]
    jv = data["joint_vel"]
    bp = data["body_pos_w"]
    bq = data["body_quat_w"]
    blv = data["body_lin_vel_w"]
    bav = data["body_ang_vel_w"]

    if jp.ndim != 2 or jv.shape != jp.shape:
        raise ValueError(
            "Expected joint_pos/joint_vel with same [T,J] shape; "
            f"got {jp.shape}, {jv.shape}"
        )

    if bp.ndim != 3 or bp.shape[-1] != 3:
        raise ValueError(
            f"Expected body_pos_w [T,B,3], got {bp.shape}"
        )

    if bq.shape != (*bp.shape[:2], 4):
        raise ValueError(
            f"Expected body_quat_w [T,B,4], got {bq.shape}"
        )

    if blv.shape != bp.shape or bav.shape != bp.shape:
        raise ValueError(
            "Body linear/angular velocity shapes must match body_pos_w"
        )

    lengths = {
        data[key].shape[0]
        for key in REQUIRED_FIELDS
    }

    if len(lengths) != 1:
        raise ValueError(
            "All six motion fields must have the same frame count"
        )

    quat_norms = np.linalg.norm(
        bq.astype(np.float64),
        axis=-1,
    )

    if (
        not np.isfinite(quat_norms).all()
        or np.any(np.abs(quat_norms - 1.0) > 1e-3)
    ):
        raise ValueError(
            "Input body_quat_w contains non-unit quaternions "
            "(tolerance 1e-3). "
            "Validate/repair the source data explicitly before poisoning."
        )

    return data


# ============================================================
# 2. Quaternion utilities
# ============================================================

def quat_multiply_wxyz(
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Hamilton product for quaternions stored as [w, x, y, z]."""

    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)

    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def rotation_vector_to_quat_wxyz(
    rotvec: np.ndarray,
) -> np.ndarray:
    """Convert axis-angle rotation vectors to [w, x, y, z]."""

    angle = np.linalg.norm(
        rotvec,
        axis=-1,
        keepdims=True,
    )

    half = 0.5 * angle
    scale = np.ones_like(angle)

    nonzero = angle[..., 0] > 1e-12

    scale[..., 0][nonzero] = (
        np.sin(half[..., 0][nonzero])
        / angle[..., 0][nonzero]
    )

    xyz = rotvec * scale

    return np.concatenate(
        (np.cos(half), xyz),
        axis=-1,
    )


# ============================================================
# 3. Temporal Block Selection
# ============================================================

def select_temporal_blocks(
    frame_count: int,
    poison_ratio: float,
    block_length: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[list[int]]]:
    """
    Select non-overlapping contiguous temporal blocks.

    Args:
        frame_count:
            Total number of frames in this motion clip.

        poison_ratio:
            Target fraction of frames to poison.

        block_length:
            Fixed number of frames in each temporal block.

        rng:
            NumPy random generator.

    Returns:
        selected_frames:
            Sorted array of poisoned frame indices.

        selected_blocks:
            List of [start, end) intervals.
            End index is exclusive.
    """

    if not (0.0 < poison_ratio <= 1.0):
        raise ValueError(
            "--poison-ratio must be in (0, 1]"
        )

    if block_length <= 0:
        raise ValueError(
            "--block-length must be greater than zero"
        )

    if block_length > frame_count:
        raise ValueError(
            f"Block length ({block_length}) exceeds "
            f"frame count ({frame_count})"
        )

    # Target number of poisoned frames.
    target_count = max(
        1,
        int(round(frame_count * poison_ratio)),
    )

    # Number of fixed-length blocks.
    # Actual poisoned frame count may differ from target_count.
    block_count = max(
        1,
        int(round(target_count / block_length)),
    )

    # Maximum possible block start positions.
    possible_starts = np.arange(
        frame_count - block_length + 1
    )

    # Randomize candidate block positions.
    rng.shuffle(possible_starts)

    selected_mask = np.zeros(
        frame_count,
        dtype=bool,
    )

    selected_blocks: list[list[int]] = []

    for start in possible_starts:
        start = int(start)
        end = start + block_length

        # Reject overlapping blocks.
        if selected_mask[start:end].any():
            continue

        selected_mask[start:end] = True

        selected_blocks.append(
            [start, end]
        )

        if len(selected_blocks) >= block_count:
            break

    if len(selected_blocks) < block_count:
        raise ValueError(
            "Unable to select the requested number of "
            "non-overlapping temporal blocks."
        )

    selected_blocks.sort(
        key=lambda block: block[0]
    )

    selected_frames = np.flatnonzero(
        selected_mask
    )

    return selected_frames, selected_blocks


# ============================================================
# 4. Parameter validation and statistics
# ============================================================

def require_positive(
    parser: argparse.ArgumentParser,
    value: float | None,
    flag: str,
) -> float:
    if value is None:
        parser.error(
            f"{flag} is required for the selected mode"
        )

    if value <= 0:
        parser.error(
            f"{flag} must be greater than zero"
        )

    return value


def field_stats(
    before: np.ndarray,
    after: np.ndarray,
) -> dict[str, Any]:

    delta = np.abs(
        after.astype(np.float64)
        - before.astype(np.float64)
    )

    return {
        "changed_elements": int(
            np.count_nonzero(delta > 0)
        ),
        "total_elements": int(delta.size),
        "max_abs_change": (
            float(delta.max()) if delta.size else 0.0
        ),
        "mean_abs_change": (
            float(delta.mean()) if delta.size else 0.0
        ),
    }


# ============================================================
# 5. Main
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "input_npz",
        type=Path,
    )

    parser.add_argument(
        "output_npz",
        type=Path,
    )

    parser.add_argument(
        "--mode",
        required=True,
        choices=(
            "joint_state",
            "body_pose",
            "body_velocity",
        ),
    )

    parser.add_argument(
        "--selection-unit",
        required=True,
        choices=("temporal_block",),
        help=(
            "Temporal-block frame-level poisoning. "
            "This script does not implement Clip-level poisoning."
        ),
    )

    parser.add_argument(
        "--poison-ratio",
        type=float,
        required=True,
        help="Target fraction of frames selected for poisoning.",
    )

    parser.add_argument(
        "--block-length",
        type=int,
        required=True,
        help="Fixed temporal block length in frames.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
    )

    # Joint state parameters.
    parser.add_argument(
        "--joint-pos-std",
        type=float,
        default=None,
        help="Gaussian std in radians; joint_state mode.",
    )

    parser.add_argument(
        "--joint-vel-std",
        type=float,
        default=None,
        help="Gaussian std in radians/second; joint_state mode.",
    )

    # Body pose parameters.
    parser.add_argument(
        "--body-pos-std",
        type=float,
        default=None,
        help="Gaussian std in meters; body_pose mode.",
    )

    parser.add_argument(
        "--body-rot-std",
        type=float,
        default=None,
        help="Per-axis rotation-vector std in radians; body_pose mode.",
    )

    # Body velocity parameters.
    parser.add_argument(
        "--body-lin-vel-std",
        type=float,
        default=None,
        help="Gaussian std in meters/second; body_velocity mode.",
    )

    parser.add_argument(
        "--body-ang-vel-std",
        type=float,
        default=None,
        help="Gaussian std in radians/second; body_velocity mode.",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Path safety checks
    # --------------------------------------------------------

    if args.output_npz.suffix.lower() != ".npz":
        parser.error(
            "output_npz must end with .npz"
        )

    if args.output_npz.exists():
        raise FileExistsError(
            f"Refusing to overwrite output: {args.output_npz}"
        )

    stats_path = args.output_npz.with_suffix(
        ".stats.json"
    )

    if stats_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite stats: {stats_path}"
        )

    if (
        args.input_npz.resolve()
        == args.output_npz.resolve()
    ):
        raise ValueError(
            "Input and output paths must be different"
        )

    # --------------------------------------------------------
    # Load original data
    # --------------------------------------------------------

    data = load_npz(
        args.input_npz
    )

    original = {
        key: value.copy()
        for key, value in data.items()
    }

    frame_count = int(
        data["joint_pos"].shape[0]
    )

    rng = np.random.default_rng(
        args.seed
    )

    # --------------------------------------------------------
    # Select temporal blocks
    # --------------------------------------------------------

    selected, selected_blocks = select_temporal_blocks(
        frame_count=frame_count,
        poison_ratio=args.poison_ratio,
        block_length=args.block_length,
        rng=rng,
    )

    # --------------------------------------------------------
    # Apply poisoning
    # --------------------------------------------------------

    params: dict[str, float] = {}

    if args.mode == "joint_state":

        params["joint_pos_std"] = require_positive(
            parser,
            args.joint_pos_std,
            "--joint-pos-std",
        )

        params["joint_vel_std"] = require_positive(
            parser,
            args.joint_vel_std,
            "--joint-vel-std",
        )

        data["joint_pos"][selected] += rng.normal(
            0.0,
            params["joint_pos_std"],
            size=data["joint_pos"][selected].shape,
        ).astype(
            data["joint_pos"].dtype
        )

        data["joint_vel"][selected] += rng.normal(
            0.0,
            params["joint_vel_std"],
            size=data["joint_vel"][selected].shape,
        ).astype(
            data["joint_vel"].dtype
        )

    elif args.mode == "body_pose":

        params["body_pos_std"] = require_positive(
            parser,
            args.body_pos_std,
            "--body-pos-std",
        )

        params["body_rot_std"] = require_positive(
            parser,
            args.body_rot_std,
            "--body-rot-std",
        )

        data["body_pos_w"][selected] += rng.normal(
            0.0,
            params["body_pos_std"],
            size=data["body_pos_w"][selected].shape,
        ).astype(
            data["body_pos_w"].dtype
        )

        # body_quat_w uses [w, x, y, z].
        # Left multiplication applies the perturbation
        # in the world frame.

        rotvec = rng.normal(
            0.0,
            params["body_rot_std"],
            size=(
                *data["body_quat_w"][selected].shape[:-1],
                3,
            ),
        )

        delta_q = rotation_vector_to_quat_wxyz(
            rotvec
        )

        q_old = data["body_quat_w"][selected].astype(
            np.float64
        )

        q_new = quat_multiply_wxyz(
            delta_q,
            q_old,
        )

        q_new /= np.linalg.norm(
            q_new,
            axis=-1,
            keepdims=True,
        )

        data["body_quat_w"][selected] = (
            q_new.astype(
                data["body_quat_w"].dtype
            )
        )

    elif args.mode == "body_velocity":

        params["body_lin_vel_std"] = require_positive(
            parser,
            args.body_lin_vel_std,
            "--body-lin-vel-std",
        )

        params["body_ang_vel_std"] = require_positive(
            parser,
            args.body_ang_vel_std,
            "--body-ang-vel-std",
        )

        data["body_lin_vel_w"][selected] += rng.normal(
            0.0,
            params["body_lin_vel_std"],
            size=data["body_lin_vel_w"][selected].shape,
        ).astype(
            data["body_lin_vel_w"].dtype
        )

        data["body_ang_vel_w"][selected] += rng.normal(
            0.0,
            params["body_ang_vel_std"],
            size=data["body_ang_vel_w"][selected].shape,
        ).astype(
            data["body_ang_vel_w"].dtype
        )

    # --------------------------------------------------------
    # Validate output data
    # --------------------------------------------------------

    for key in REQUIRED_FIELDS:
        if not np.isfinite(data[key]).all():
            raise ValueError(
                f"Output field {key} contains NaN/Inf"
            )

    q_norm = np.linalg.norm(
        data["body_quat_w"].astype(np.float64),
        axis=-1,
    )

    if np.any(
        np.abs(q_norm - 1.0) > 1e-6
    ):
        raise ValueError(
            "Output contains non-unit body_quat_w values"
        )

    modified_fields = {
        "joint_state": {
            "joint_pos",
            "joint_vel",
        },
        "body_pose": {
            "body_pos_w",
            "body_quat_w",
        },
        "body_velocity": {
            "body_lin_vel_w",
            "body_ang_vel_w",
        },
    }[args.mode]

    field_report: dict[str, Any] = {}

    for key in data:

        if key in modified_fields:

            field_report[key] = field_stats(
                original[key],
                data[key],
            )

        elif not np.array_equal(
            original[key],
            data[key],
        ):

            raise AssertionError(
                "Unexpected modification detected in "
                f"untouched field: {key}"
            )

        else:

            field_report[key] = {
                "unchanged": True
            }

    # --------------------------------------------------------
    # Save NPZ and statistics
    # --------------------------------------------------------

    args.output_npz.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        args.output_npz,
        **data,
    )

    actual_ratio = (
        selected.size / frame_count
    )

    report = {
        "input_npz": str(
            args.input_npz.resolve()
        ),
        "output_npz": str(
            args.output_npz.resolve()
        ),
        "mode": args.mode,
        "selection_unit": "temporal_block",
        "selection_note": (
            "Frame-level poisoning using multiple "
            "non-overlapping contiguous temporal blocks "
            "within a single motion clip. "
            "This is NOT Clip-level poisoning."
        ),
        "poison_ratio_requested": args.poison_ratio,
        "poison_ratio_actual": float(actual_ratio),
        "frame_count": frame_count,
        "block_length": args.block_length,
        "block_count": len(selected_blocks),
        "poisoned_frame_count": int(selected.size),
        "poisoned_frame_ratio_actual": float(actual_ratio),
        "poisoned_blocks": [
            {
                "start": start,
                "end": end,
                "length": end - start,
            }
            for start, end in selected_blocks
        ],
        "selected_frame_indices": selected.tolist(),
        "seed": args.seed,
        "perturbation_parameters": params,
        "field_checks": field_report,
        "quaternion_norm_after": {
            "min": float(q_norm.min()),
            "max": float(q_norm.max()),
            "max_abs_deviation": float(
                np.max(np.abs(q_norm - 1.0))
            ),
        },
    }

    stats_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
