import argparse
import csv
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmark.console import console
from envs.rl.common.profile import compose_profile
from envs.rl.sb3.config import structure_single_arm_config
from envs.rl.sb3.train import train
from finest_runtime import output_root


DEFAULT_ASSETS = (
    "circle_clearance_1mm_rect_fixture_rlscale1p5_v2",
    "square_clearance_1mm_rect_fixture_rlscale1p5_v2",
    "triangle_upright_clearance_1mm_rect_fixture_rlscale1p5_v2",
    "pentagon_clearance_1mm_rect_fixture_rlscale1p5_v2",
    "octagon_clearance_1mm_rect_fixture_rlscale1p5_v2",
    "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v3",
    "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v3",
)


def _default_report_root() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_root() / "validation" / "single_arm_rl_asset_smoke" / stamp


def _train_config(args: argparse.Namespace, asset_id: str, run_dir: Path, seed: int):
    if asset_id.startswith(("usb_a_", "type_c_")):
        connector = "usb_a" if asset_id.startswith("usb_a_") else "type_c"
        profile = f"config/connector_insert/sb3/{connector}_phase_episode_noise_5deg_5m/train.yaml"
    else:
        profile = "config/regular_insert/sb3/default/train.yaml"
    overrides = [
        f"environment.asset_id={asset_id}",
        f"run.dir={run_dir}",
        "run.resume=false",
        f"training.total_timesteps={args.total_timesteps}",
        f"training.max_total_timesteps={args.total_timesteps}",
        f"training.num_envs={args.num_envs}",
        f"training.vec_env={args.vec_env}",
        f"training.seed={seed}",
        f"training.device={args.device}",
        "training.progress_bar=false",
        f"environment.cameras=[{args.cameras}]",
        f"algorithm.n_steps={args.n_steps}",
        f"algorithm.batch_size={args.batch_size}",
        f"algorithm.n_epochs={args.n_epochs}",
        f"algorithm.learning_rate={args.learning_rate}",
        f"algorithm.gamma={args.gamma}",
        f"algorithm.gae_lambda={args.gae_lambda}",
        f"algorithm.clip_range={args.clip_range}",
        f"algorithm.target_kl={args.target_kl}",
        f"checkpoint.every_timesteps={args.checkpoint_freq}",
        f"policy.recurrent.enabled={str(args.algo == 'recurrent_ppo').lower()}",
        "policy.actor_layers=[32]", "policy.critic_layers=[32]",
        "policy.recurrent.hidden_size=32", "policy.recurrent.num_layers=1",
        "eval_video.enabled=false", "wandb.mode=disabled",
    ]
    for name in ("physics_profile", "safety_profile", "gripper_hold_width"):
        value = getattr(args, name)
        if value is not None:
            overrides.append(f"environment.{name}={value}")
    if args.held_peg_mass not in (None, "auto"):
        overrides.append(f"environment.held_peg_mass={float(args.held_peg_mass)}")
    _, source = compose_profile(profile, overrides=overrides, expected_mode="train")
    return structure_single_arm_config("train", source)


def _write_summary(path: Path, rows: Sequence[dict[str, object]]) -> None:
    fieldnames = ("asset_id", "status", "seed", "wall_time_sec", "run_dir", "error")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_smoke(args: argparse.Namespace) -> Path:
    asset_ids = tuple(args.asset_id) if args.asset_id else DEFAULT_ASSETS
    report_root = args.report_root or _default_report_root()
    runs_root = report_root / "runs"
    report_root.mkdir(parents=True, exist_ok=True)
    runs_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for index, asset_id in enumerate(asset_ids):
        seed = args.seed + index
        run_dir = runs_root / asset_id
        console.print(
            f"[sb3-asset-smoke] start asset_id={asset_id} seed={seed} run_dir={run_dir}"
        )
        start_time = time.time()
        row: dict[str, object] = {
            "asset_id": asset_id,
            "status": "PASS",
            "seed": seed,
            "wall_time_sec": 0.0,
            "run_dir": str(run_dir),
            "error": "",
        }
        try:
            train(_train_config(args, asset_id, run_dir, seed))
        except Exception as exc:  # pragma: no cover - smoke script diagnostic path
            row["status"] = "FAIL"
            row["error"] = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            (run_dir / "error.txt").parent.mkdir(parents=True, exist_ok=True)
            with (run_dir / "error.txt").open("w", encoding="utf-8") as f:
                f.write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
            console.print(
                f"[sb3-asset-smoke] fail asset_id={asset_id}: {row['error']}",
                style="error",
            )
            if not args.continue_on_error:
                row["wall_time_sec"] = round(time.time() - start_time, 3)
                rows.append(row)
                _write_summary(report_root / "summary.csv", rows)
                raise
        finally:
            row["wall_time_sec"] = round(time.time() - start_time, 3)

        rows.append(row)
        _write_summary(report_root / "summary.csv", rows)
        console.print(
            f"[sb3-asset-smoke] {row['status']} asset_id={asset_id} "
            f"elapsed={row['wall_time_sec']}s",
            style="success" if row["status"] == "PASS" else "error",
        )

    console.print(
        f"[sb3-asset-smoke] summary={report_root / 'summary.csv'}", style="success"
    )
    return report_root


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tiny SB3 training smoke tests across generated FINEST assets.")
    parser.add_argument("--asset-id", action="append", default=[], help="Asset id to test. Repeatable.")
    parser.add_argument("--report-root", type=Path, default=None)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--algo", choices=("ppo", "recurrent_ppo"), default="ppo")
    parser.add_argument("--total-timesteps", type=int, default=8)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--vec-env", choices=("dummy", "subproc"), default="dummy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cameras", default="front")
    parser.add_argument("--n-steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--n-epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--target-kl", type=float, default=0.008)
    parser.add_argument("--checkpoint-freq", type=int, default=100_000)
    parser.add_argument("--physics-profile", default="current")
    parser.add_argument("--safety-profile", default="current")
    parser.add_argument(
        "--held-peg-mass",
        default=None,
        help="Held peg mass in kg, or 'auto' to use the selected profile's mass.",
    )
    parser.add_argument("--gripper-hold-width", type=float, default=None)
    args = parser.parse_args()
    run_smoke(args)


if __name__ == "__main__":
    main()
