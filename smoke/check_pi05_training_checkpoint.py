"""Validate the artifacts from the 10-step π0.5 training smoke."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--expected-steps", type=int, nargs="+", required=True)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    actual_steps = sorted(
        int(path.name)
        for path in run_dir.iterdir()
        if path.is_dir() and path.name.isdigit()
    )
    if actual_steps != args.expected_steps:
        raise ValueError(
            f"Expected checkpoints {args.expected_steps}, found {actual_steps}"
        )
    if list(run_dir.glob("tmp_*")):
        raise ValueError("Temporary checkpoint directories remain after training")
    for step in actual_steps:
        checkpoint = run_dir / str(step)
        required = (
            checkpoint / "model.safetensors",
            checkpoint / "optimizer.pt",
            checkpoint / "metadata.pt",
        )
        missing = [path.name for path in required if not path.is_file()]
        if missing:
            raise ValueError(f"Checkpoint {step} is incomplete: {missing}")
        metadata = torch.load(
            checkpoint / "metadata.pt",
            map_location="cpu",
            weights_only=False,
        )
        if int(metadata["global_step"]) != step:
            raise ValueError(f"Checkpoint {step} metadata step mismatch")
        norm_stats = list((checkpoint / "assets").rglob("norm_stats.json"))
        if len(norm_stats) != 1:
            raise ValueError(
                f"Checkpoint {step} must contain exactly one norm_stats.json"
            )
    print(f"π0.5 training checkpoints passed: steps={actual_steps}")


if __name__ == "__main__":
    main()
