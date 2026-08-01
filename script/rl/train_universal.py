from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

import torch

from envs.rl.common.profile import PROJECT_ROOT, compose_profile
from envs.rl.mjlab.config import (
    config_fingerprint,
    config_for_universal_asset,
    derive_training_plan,
    resolved_config,
)
from envs.rl.mjlab.layout import latest_checkpoint
from envs.rl.mjlab.universal import shape_condition, universal_asset_ids


DEFAULT_CONFIG = Path(
    "task_config/regular_insert/mjlab/universal_circle_square_hex/train.yaml"
)
STATE_SCHEMA = "insertjoco.universal_mjlab_schedule.v1"


@dataclass(frozen=True)
class Phase:
    index: int
    asset_id: str
    start_iteration: int
    target_iteration: int


def build_phase_plan(
    *,
    total_iterations: int,
    phase_iterations: int,
    asset_ids: Sequence[str],
) -> list[Phase]:
    if total_iterations <= 0:
        raise ValueError("total_iterations must be positive")
    if phase_iterations <= 0:
        raise ValueError("phase_iterations must be positive")
    if len(asset_ids) < 2:
        raise ValueError("Universal training requires at least two assets")
    phases: list[Phase] = []
    start = 0
    index = 0
    while start < total_iterations:
        target = min(total_iterations, start + phase_iterations)
        phases.append(
            Phase(
                index=index,
                asset_id=str(asset_ids[index % len(asset_ids)]),
                start_iteration=start,
                target_iteration=target,
            )
        )
        start = target
        index += 1
    return phases


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train one recurrent MJLab policy across a round-robin sequence "
            "of static insert geometries."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Schedule output root; a timestamped data set is used by default.",
    )
    parser.add_argument(
        "--phase-iterations",
        type=int,
        default=32,
        help="PPO iterations per geometry before rotating to the next shape.",
    )
    parser.add_argument(
        "--max-phases",
        type=int,
        default=None,
        help="Optional bounded launch count, primarily for controlled validation.",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Validate and print the complete schedule without launching training.",
    )
    parser.add_argument(
        "--device-check",
        default="cpu",
        help="Device used for the tiny condition-tensor validation in plan mode.",
    )
    return parser


def _validate_conditions(config: dict, *, device: str) -> dict[str, object]:
    asset_ids = universal_asset_ids(config["environment"])
    baseline = config_fingerprint(config, world_size=1)
    rows: list[dict[str, object]] = []
    for expected_index, asset_id in enumerate(asset_ids):
        phase = config_for_universal_asset(config, asset_id)
        if config_fingerprint(phase, world_size=1) != baseline:
            raise RuntimeError("Universal phase changed the resume fingerprint")
        condition = shape_condition(
            phase["environment"],
            num_envs=2,
            device=device,
        )
        assert condition is not None
        if condition.shape != (2, len(asset_ids)):
            raise RuntimeError("Unexpected universal condition shape")
        if not torch.all(condition[:, expected_index] == 1.0):
            raise RuntimeError("Universal condition index does not match asset order")
        rows.append(
            {
                "asset_id": asset_id,
                "shape_id": phase["environment"]["universal_policy"]["shape_ids"][
                    expected_index
                ],
                "condition_index": expected_index,
            }
        )
    return {
        "encoding": "one_hot",
        "condition_dim": len(asset_ids),
        "device": str(torch.device(device)),
        "phases": rows,
        "resume_fingerprint": baseline,
    }


def _write_state(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.max_phases is not None and args.max_phases <= 0:
        raise ValueError("--max-phases must be positive")
    profile, source = compose_profile(args.config, expected_mode="train")
    if profile.backend_name != "mjlab":
        raise ValueError("Universal shape training currently requires MJLab")
    config = resolved_config(source, mode="train")
    asset_ids = universal_asset_ids(config["environment"])
    if not asset_ids:
        raise ValueError("The selected profile does not enable universal_policy")
    plan = derive_training_plan(config, world_size=1)
    phases = build_phase_plan(
        total_iterations=plan.max_iterations,
        phase_iterations=args.phase_iterations,
        asset_ids=asset_ids,
    )
    condition_check = _validate_conditions(config, device=args.device_check)
    scheduled = phases[: args.max_phases] if args.max_phases else phases
    summary = {
        "schema": STATE_SCHEMA,
        "profile": str(profile.path),
        "total_timesteps": plan.target_timesteps,
        "global_batch_size": plan.global_batch_size,
        "total_iterations": plan.max_iterations,
        "phase_iterations": args.phase_iterations,
        "condition": condition_check,
        "phases": [asdict(phase) for phase in scheduled],
    }
    if args.plan_only:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = (
        args.output_root
        if args.output_root is not None
        else Path("logs/rl/mjlab/regular_insert/universal") / stamp
    ).expanduser().resolve()
    state_path = output_root / "universal_state.json"
    if state_path.exists():
        raise FileExistsError(
            f"Schedule state already exists; choose a new --output-root: {state_path}"
        )
    checkpoint: Path | None = None
    for phase in scheduled:
        shape_id = config_for_universal_asset(
            config, phase.asset_id
        )["environment"]["universal_policy"]["shape_ids"][
            asset_ids.index(phase.asset_id)
        ]
        experiment = f"phase_{phase.index:04d}_{shape_id}"
        run_dir = output_root / experiment / "run"
        command = [
            sys.executable,
            "-m",
            "script.rl.train",
            "--config",
            str(profile.path),
            f"environment.asset_id={phase.asset_id}",
            f"experiment.name={experiment}",
            f"run.log_root={output_root}",
            (
                "run.resume_checkpoint=null"
                if checkpoint is None
                else f"run.resume_checkpoint={checkpoint}"
            ),
            f"hydra.run.dir={run_dir}",
            "evaluation.enabled=false",
            "video.enabled=false",
        ]
        state = {
            **summary,
            "status": "running",
            "output_root": str(output_root),
            "active_phase": asdict(phase),
            "source_checkpoint": None if checkpoint is None else str(checkpoint),
        }
        _write_state(state_path, state)
        environment = os.environ.copy()
        environment["FORCEBENCH_MAX_ITERATIONS"] = str(phase.target_iteration)
        subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            check=True,
        )
        checkpoint = latest_checkpoint(run_dir)
        _write_state(
            state_path,
            {
                **summary,
                "status": "phase_complete",
                "output_root": str(output_root),
                "completed_phase": asdict(phase),
                "checkpoint": str(checkpoint),
            },
        )
    _write_state(
        state_path,
        {
            **summary,
            "status": "complete",
            "output_root": str(output_root),
            "checkpoint": None if checkpoint is None else str(checkpoint),
        },
    )


if __name__ == "__main__":
    main()

