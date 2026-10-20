"""Run the three mandatory Sim2Real checkpoint qualification suites."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from envs.rl.mjlab.config import load_run_config
from envs.rl.mjlab.eval import evaluate_checkpoint
from envs.rl.mjlab.layout import latest_checkpoint


QUALIFICATION_THRESHOLDS = {
    "nominal": 0.95,
    "full_dr": 0.90,
    "stress_1p25": 0.70,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Qualify a Sim2Real checkpoint on nominal, full-DR, and stress suites."
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--episodes", type=int, default=4096)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--reuse-completed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Reuse a matching completed suite summary. This makes a 4096-episode "
            "qualification resumable after an interrupted later suite."
        ),
    )
    return parser


def load_completed_summary(
    path: Path,
    *,
    checkpoint: Path,
    suite: str,
    episodes: int,
    seed: int,
) -> dict[str, object] | None:
    """Return a complete, identity-matched suite summary when one exists."""
    if not path.is_file():
        return None
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
        summary_checkpoint = Path(str(summary["checkpoint"])).resolve()
        matches = (
            summary_checkpoint == checkpoint.resolve()
            and str(summary["qualification_suite"]) == suite
            and int(summary["episodes"]) == episodes
            and int(summary["seed"]) == seed
            and float(summary["completed_rate"]) == 1.0
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return summary if matches else None


def main() -> int:
    args = build_parser().parse_args()
    if args.episodes < 4096:
        raise ValueError("Sim2Real qualification requires at least 4096 episodes per suite")
    run_dir = args.run_dir.expanduser().resolve()
    config = load_run_config(run_dir)
    if config["environment"]["task_id"] != "sim2real_insert":
        raise ValueError("Only sim2real_insert checkpoints can be qualified")
    if args.checkpoint is None:
        checkpoint = latest_checkpoint(run_dir)
    else:
        checkpoint = args.checkpoint.expanduser()
        if not checkpoint.is_absolute():
            direct = run_dir / checkpoint
            checkpoint = (
                direct
                if direct.is_file()
                else run_dir / "checkpoints" / checkpoint
            )
        checkpoint = checkpoint.resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else run_dir / "qualification" / checkpoint.stem
    )
    report: dict[str, object] = {
        "checkpoint": str(checkpoint),
        "episodes_per_suite": int(args.episodes),
        "thresholds": QUALIFICATION_THRESHOLDS,
        "suites": {},
    }
    all_passed = True
    suites = report["suites"]
    assert isinstance(suites, dict)
    for suite, threshold in QUALIFICATION_THRESHOLDS.items():
        suite_output_dir = output_dir / suite
        summary = None
        if args.reuse_completed:
            summary = load_completed_summary(
                suite_output_dir / "summary.json",
                checkpoint=checkpoint,
                suite=suite,
                episodes=int(args.episodes),
                seed=int(args.seed),
            )
        if summary is None:
            summary = evaluate_checkpoint(
                run_dir=run_dir,
                checkpoint=checkpoint,
                output_dir=suite_output_dir,
                episodes=int(args.episodes),
                num_envs=int(args.num_envs),
                max_steps=500,
                seed=int(args.seed),
                device=str(args.device),
                qualification_suite=suite,
            )
        else:
            print(f"reusing={suite_output_dir / 'summary.json'}")
        success_rate = float(summary["valid_success_rate"])
        passed = success_rate >= threshold
        suites[suite] = {
            "threshold": threshold,
            "valid_success_rate": success_rate,
            "passed": passed,
            "summary": summary,
        }
        all_passed &= passed
    report["passed"] = all_passed
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "qualification.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"qualification={report_path}\npassed={all_passed}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
