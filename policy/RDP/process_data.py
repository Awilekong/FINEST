"""Convert InsertJoco benchmark episodes into an RDP replay buffer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from benchmark.config import load_config as load_yaml
from policy.workflow import resolve_il_workflow
from policy.RDP.contract import ImageTransform
from policy.RDP.conversion import (
    convert_dataset,
    discover_episode_dirs,
    validate_converted_dataset,
)

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/process_data.yaml"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--task-mode",
        choices=("insert_only", "grasp_then_insert"),
    )
    parser.add_argument(
        "--image-mode",
        choices=("letterbox", "original"),
    )
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        metavar=("HEIGHT", "WIDTH"),
    )
    parser.add_argument("--temporal-stride", type=int)
    parser.add_argument("--nominal-gripper-width", type=float)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--validate-output", type=Path)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--task")
    parser.add_argument("--profile")
    parser.add_argument("--episodes", type=int)
    return parser


def _resolved_config(args: argparse.Namespace) -> dict:
    config = load_yaml(args.config)
    source = config.setdefault("source", {})
    output = config.setdefault("output", {})
    image = config.setdefault("image", {})
    trajectory = config.setdefault("trajectory", {})
    if any(value is not None for value in (args.task, args.profile, args.episodes)):
        if any(value is None for value in (args.task, args.profile, args.episodes)):
            raise ValueError(
                "--task, --profile, and --episodes must be provided together"
            )
        workflow = resolve_il_workflow(
            policy_directory="RDP",
            task_id=args.task,
            profile_ref=args.profile,
            episode_count=args.episodes,
        )
        config["task_mode"] = workflow.task_mode
        source["dataset_dir"] = str(workflow.raw_dataset)
        output["dataset_dir"] = str(workflow.processed_dataset)
    if args.task_mode is not None:
        config["task_mode"] = args.task_mode
    if args.source_dir is not None:
        source["dataset_dir"] = str(args.source_dir)
    if args.output_dir is not None:
        output["dataset_dir"] = str(args.output_dir)
    if args.image_mode is not None:
        image["mode"] = args.image_mode
    if args.image_size is not None:
        image["height"], image["width"] = args.image_size
    if args.temporal_stride is not None:
        trajectory["temporal_stride"] = args.temporal_stride
    if args.nominal_gripper_width is not None:
        trajectory["nominal_gripper_width"] = args.nominal_gripper_width
    if args.overwrite:
        output["overwrite"] = True
    return config


def _options(
    config: dict,
) -> tuple[Path, Path, ImageTransform, int, float, bool, str]:
    source = config["source"]
    output = config["output"]
    image = config["image"]
    trajectory = config["trajectory"]
    transform = ImageTransform(
        mode=str(image["mode"]),
        height=int(image["height"]),
        width=int(image["width"]),
        pad_value=int(image.get("pad_value", 0)),
    )
    transform.validate()
    temporal_stride = int(trajectory["temporal_stride"])
    nominal_gripper_width = float(trajectory["nominal_gripper_width"])
    task_mode = str(config.get("task_mode", "insert_only"))
    if task_mode not in {"insert_only", "grasp_then_insert"}:
        raise ValueError(f"Unsupported task_mode={task_mode!r}")
    if temporal_stride <= 0:
        raise ValueError("trajectory.temporal_stride must be positive")
    return (
        Path(source["dataset_dir"]),
        Path(output["dataset_dir"]),
        transform,
        temporal_stride,
        nominal_gripper_width,
        bool(output.get("overwrite", False)),
        task_mode,
    )


def _main() -> None:
    args = _parser().parse_args()
    if args.validate_output is not None:
        result = validate_converted_dataset(args.validate_output)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            image_shape = result["image_shapes_hwc"]["external_img"]
            print(
                "[RDP] validation passed "
                f"episodes={result['episode_count']} "
                f"steps={result['total_steps']} "
                f"image={image_shape[0]}x{image_shape[1]}"
            )
        return
    config = _resolved_config(args)
    (
        source_dir,
        output_dir,
        image_transform,
        temporal_stride,
        nominal_gripper_width,
        overwrite,
        task_mode,
    ) = _options(config)
    if args.validate_config:
        print("[RDP] configuration valid")
        return
    episode_count = len(discover_episode_dirs(source_dir))
    image_label = (
        "original"
        if image_transform.mode == "original"
        else f"{image_transform.height}x{image_transform.width}"
    )
    print(
        "[RDP] conversion started "
        f"episodes={episode_count} "
        f"image={image_label} "
        f"stride={temporal_stride}"
        f" task_mode={task_mode}"
    )
    progress_interval = max(1, episode_count // 10)

    def print_progress(
        completed: int,
        total: int,
        record: dict,
    ) -> None:
        if (
            completed == 1
            or completed == total
            or completed % progress_interval == 0
        ):
            print(
                f"[RDP] progress {completed}/{total} "
                f"steps={record['output_end']}",
                flush=True,
            )

    summary = convert_dataset(
        source_dir,
        output_dir,
        image_transform=image_transform,
        temporal_stride=temporal_stride,
        nominal_gripper_width=nominal_gripper_width,
        overwrite=overwrite,
        progress_callback=print_progress,
        task_mode=task_mode,
    )
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(
            "[RDP] conversion completed "
            f"episodes={summary['episode_count']} "
            f"steps={summary['total_steps']} "
            f"output={output_dir}"
        )


def main() -> None:
    try:
        _main()
    except Exception as error:  # noqa: BLE001
        print(f"[RDP] failed: {error}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
