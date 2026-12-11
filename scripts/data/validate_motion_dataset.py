#!/usr/bin/env python3
"""Validate a mjlab/BeyondMimic motion NPZ without modifying it."""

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


def _array_info(array: np.ndarray) -> dict[str, Any]:
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "finite": bool(np.isfinite(array).all()) if np.issubdtype(array.dtype, np.number) else None,
    }


def validate(path: Path, quat_tolerance: float) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    if not path.is_file():
        raise FileNotFoundError(f"NPZ file not found: {path}")

    with np.load(path, allow_pickle=False) as archive:
        keys = list(archive.files)
        missing = [key for key in REQUIRED_FIELDS if key not in keys]
        if missing:
            raise ValueError(f"Missing required fields: {missing}")

        data = {key: np.array(archive[key], copy=True) for key in keys}

    info = {key: _array_info(value) for key, value in data.items()}

    for key in REQUIRED_FIELDS:
        arr = data[key]
        if not np.issubdtype(arr.dtype, np.number):
            errors.append(f"{key}: expected numeric dtype, got {arr.dtype}")
            continue
        if not np.isfinite(arr).all():
            count = int(arr.size - np.isfinite(arr).sum())
            errors.append(f"{key}: contains {count} NaN/Inf values")

    jp = data["joint_pos"]
    jv = data["joint_vel"]
    bp = data["body_pos_w"]
    bq = data["body_quat_w"]
    blv = data["body_lin_vel_w"]
    bav = data["body_ang_vel_w"]

    if jp.ndim != 2:
        errors.append(f"joint_pos must be [T, J], got {jp.shape}")
    if jv.ndim != 2:
        errors.append(f"joint_vel must be [T, J], got {jv.shape}")
    if bp.ndim != 3 or bp.shape[-1] != 3:
        errors.append(f"body_pos_w must be [T, B, 3], got {bp.shape}")
    if bq.ndim != 3 or bq.shape[-1] != 4:
        errors.append(f"body_quat_w must be [T, B, 4], got {bq.shape}")
    if blv.ndim != 3 or blv.shape[-1] != 3:
        errors.append(f"body_lin_vel_w must be [T, B, 3], got {blv.shape}")
    if bav.ndim != 3 or bav.shape[-1] != 3:
        errors.append(f"body_ang_vel_w must be [T, B, 3], got {bav.shape}")

    valid_shapes = (
        jp.ndim == 2
        and jv.ndim == 2
        and bp.ndim == 3 and bp.shape[-1] == 3
        and bq.ndim == 3 and bq.shape[-1] == 4
        and blv.ndim == 3 and blv.shape[-1] == 3
        and bav.ndim == 3 and bav.shape[-1] == 3
    )

    frame_count = None
    if valid_shapes:
        frame_lengths = {
            "joint_pos": jp.shape[0],
            "joint_vel": jv.shape[0],
            "body_pos_w": bp.shape[0],
            "body_quat_w": bq.shape[0],
            "body_lin_vel_w": blv.shape[0],
            "body_ang_vel_w": bav.shape[0],
        }
        if len(set(frame_lengths.values())) != 1:
            errors.append(f"Inconsistent frame counts: {frame_lengths}")
        else:
            frame_count = int(jp.shape[0])

        if jv.shape != jp.shape:
            errors.append(f"joint_vel shape {jv.shape} != joint_pos shape {jp.shape}")
        body_count = bp.shape[1]
        if bq.shape[:2] != (bp.shape[0], body_count):
            errors.append("body_quat_w time/body dimensions do not match body_pos_w")
        if blv.shape[:2] != (bp.shape[0], body_count):
            errors.append("body_lin_vel_w time/body dimensions do not match body_pos_w")
        if bav.shape[:2] != (bp.shape[0], body_count):
            errors.append("body_ang_vel_w time/body dimensions do not match body_pos_w")

        if bq.size and np.isfinite(bq).all():
            norms = np.linalg.norm(bq.astype(np.float64), axis=-1)
            max_dev = float(np.max(np.abs(norms - 1.0)))
            bad_count = int(np.count_nonzero(np.abs(norms - 1.0) > quat_tolerance))
            info["body_quat_w"]["norm_min"] = float(norms.min())
            info["body_quat_w"]["norm_max"] = float(norms.max())
            info["body_quat_w"]["max_abs_norm_deviation"] = max_dev
            info["body_quat_w"]["outside_tolerance_count"] = bad_count
            if bad_count:
                warnings.append(
                    f"body_quat_w: {bad_count} quaternions differ from unit norm "
                    f"by more than {quat_tolerance}"
                )

    fps_info = None
    if "fps" in data:
        fps = np.asarray(data["fps"])
        fps_info = {"shape": list(fps.shape), "values": fps.tolist()}
        if not np.issubdtype(fps.dtype, np.number) or not np.isfinite(fps).all():
            errors.append("fps must contain finite numeric values")
        elif fps.size and np.any(fps <= 0):
            errors.append("fps must be positive")

    return {
        "file": str(path.resolve()),
        "exists": True,
        "frame_count": frame_count,
        "fields": info,
        "extra_fields": [key for key in keys if key not in REQUIRED_FIELDS and key != "fps"],
        "fps": fps_info,
        "warnings": warnings,
        "errors": errors,
        "valid": len(errors) == 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_npz", type=Path, help="Input motion NPZ")
    parser.add_argument("--quat-tolerance", type=float, default=1e-3)
    parser.add_argument("--report-json", type=Path, default=None)
    args = parser.parse_args()

    if args.quat_tolerance <= 0:
        parser.error("--quat-tolerance must be positive")

    report = validate(args.input_npz, args.quat_tolerance)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        if args.report_json.exists():
            raise FileExistsError(f"Refusing to overwrite report: {args.report_json}")
        args.report_json.write_text(rendered + "\n", encoding="utf-8")

    raise SystemExit(0 if report["valid"] else 1)


if __name__ == "__main__":
    main()
