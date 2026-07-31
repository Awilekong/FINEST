"""Package a native checkpoint emitted by a staged/external trainer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .checkpoint_manifest import package_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy",
        required=True,
        choices=("act", "dp", "rdp", "vitacformer", "pi05"),
    )
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--task-mode", required=True)
    parser.add_argument("--prediction-horizon", type=int, required=True)
    parser.add_argument("--state-field", action="append", required=True)
    parser.add_argument("--image-field", action="append", required=True)
    args = parser.parse_args()
    metadata_path = args.dataset / "dataset_meta.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    package_checkpoint(
        policy_name=args.policy,
        native_weight=args.weight,
        run_directory=args.run,
        training_config={
            "task_mode": args.task_mode,
            "dataset": {"directory": str(args.dataset)},
        },
        dataset_metadata=metadata,
        prediction_horizon=args.prediction_horizon,
        observation_requirements={
            "state_fields": args.state_field,
            "image_fields": args.image_field,
        },
    )


if __name__ == "__main__":
    main()
