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
from envs.rl.sb3.train import train_from_args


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
    return Path("docs") / "reports" / "single_arm_rl_asset_smoke" / stamp


def _train_args(args: argparse.Namespace, asset_id: str, run_dir: Path, seed: int) -> list[str]:
    values = [
        "--algo",
        args.algo,
        "--total-timesteps",
        str(args.total_timesteps),
        "--num-envs",
        str(args.num_envs),
        "--vec-env",
        args.vec_env,
        "--seed",
        str(seed),
        "--device",
        args.device,
        "--run-dir",
        str(run_dir),
        "--asset-id",
        asset_id,
        "--cameras",
        args.cameras,
        "--n-steps",
        str(args.n_steps),
        "--batch-size",
        str(args.batch_size),
        "--n-epochs",
        str(args.n_epochs),
        "--learning-rate",
        str(args.learning_rate),
        "--gamma",
        str(args.gamma),
        "--gae-lambda",
        str(args.gae_lambda),
        "--clip-range",
        str(args.clip_range),
        "--target-kl",
        str(args.target_kl),
        "--checkpoint-freq",
        str(args.checkpoint_freq),
        "--no-progress-bar",
    ]
    if args.physics_profile:
        values.extend(["--physics-profile", args.physics_profile])
    if args.safety_profile:
        values.extend(["--safety-profile", args.safety_profile])
    if args.held_peg_mass is not None:
        values.extend(["--held-peg-mass", str(args.held_peg_mass)])
    if args.gripper_hold_width is not None:
        values.extend(["--gripper-hold-width", str(args.gripper_hold_width)])
    return values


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
            train_from_args(_train_args(args, asset_id, run_dir, seed))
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
    parser = argparse.ArgumentParser(description="Run tiny SB3 training smoke tests across generated InsertJoco assets.")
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
        help="Held peg mass in kg, or 'auto' to use the training script's generated-asset-aware mass.",
    )
    parser.add_argument("--gripper-hold-width", type=float, default=None)
    args = parser.parse_args()
    run_smoke(args)


if __name__ == "__main__":
    main()
