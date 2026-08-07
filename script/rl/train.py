from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

from omegaconf import OmegaConf

from envs.rl.common.profile import compose_profile
from envs.tasks import BackendId


DEFAULT_CONFIG = Path("config/regular_insert/sb3/default/train.yaml")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train an InsertJoco RL profile.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--resolve",
        action="store_true",
        help="Print the fully composed and validated configuration.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the profile and print the launch selection without training.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    args, overrides = _parser().parse_known_args(argv)
    profile, source = compose_profile(
        args.config,
        overrides=overrides,
        expected_mode="train",
    )

    if profile.backend_id is BackendId.CPU_SB3:
        from envs.rl.sb3.config import structure_single_arm_config

        config = structure_single_arm_config("train", source)
        if args.resolve:
            print(OmegaConf.to_yaml(config, resolve=True), end="")
        if args.dry_run or args.resolve:
            print(
                f"profile={profile.task_id}/{profile.backend_name}/{profile.profile}"
            )
            return
        from envs.rl.sb3.train import train

        train(config)
        return

    from envs.rl.mjlab.config import resolved_config

    config = resolved_config(source, mode="train")
    if args.resolve:
        print(OmegaConf.to_yaml(OmegaConf.create(config), resolve=True), end="")
    if args.dry_run or args.resolve:
        print(f"profile={profile.task_id}/{profile.backend_name}/{profile.profile}")
        return
    from envs.rl.mjlab.train import train_from_config

    train_from_config(source)


if __name__ == "__main__":
    main()
