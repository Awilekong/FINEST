"""Run staged Virtual Guidance Wrench proof-of-concept experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.virtual_guidance_poc import (
    run_contact_calibration,
    run_contact_replays,
    run_demonstration,
    run_free_space_replays,
    run_hybrid_contact_experiment,
    run_zero_feedback_ablation,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=(
            "calibration",
            "demonstration",
            "free_replay",
            "contact_replay",
            "ablation",
            "hybrid_contact",
        ),
        required=True,
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/virtual_guidance_wrench_v5_wrist"),
    )
    parser.add_argument(
        "--demonstration-path",
        type=Path,
        default=None,
        help="Optional frozen demonstration used by the hybrid_contact stage.",
    )
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()

    if args.stage == "calibration":
        result = run_contact_calibration(
            output_root=args.output_root / "calibration",
            render=not args.no_render,
        )
    elif args.stage == "demonstration":
        result = run_demonstration(
            repository_root=Path.cwd(),
            output_root=args.output_root / "demonstration",
            calibration_path=args.output_root / "calibration" / "calibration.json",
            render=not args.no_render,
        )
    elif args.stage == "free_replay":
        result = run_free_space_replays(
            repository_root=Path.cwd(),
            output_root=args.output_root / "free_replay",
            demonstration_path=(
                args.output_root / "demonstration" / "demonstration.zarr"
            ),
        )
    elif args.stage == "contact_replay":
        result = run_contact_replays(
            repository_root=Path.cwd(),
            output_root=args.output_root / "contact_replay",
            demonstration_path=(
                args.output_root / "demonstration" / "demonstration.zarr"
            ),
            free_summary_path=args.output_root / "free_replay" / "summary.json",
            render=not args.no_render,
        )
    elif args.stage == "ablation":
        result = run_zero_feedback_ablation(
            repository_root=Path.cwd(),
            output_root=args.output_root / "ablation",
            demonstration_path=(
                args.output_root / "demonstration" / "demonstration.zarr"
            ),
            policy_replay_path=(
                args.output_root / "contact_replay" / "policy_50hz.zarr"
            ),
            render=not args.no_render,
        )
    else:
        result = run_hybrid_contact_experiment(
            repository_root=Path.cwd(),
            output_root=args.output_root / "hybrid_contact",
            demonstration_path=args.demonstration_path
            or args.output_root / "demonstration" / "demonstration.zarr",
            render=not args.no_render,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
