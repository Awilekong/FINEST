"""Select and evaluate the two Circle ViTacFormer padding-only 200k runs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmark.common import atomic_write_json, repo_path
from script.il.run_vitacformer_insert_only_noise_matrix import (
    _package_checkpoint,
    evaluate,
    ranking_key,
)


@dataclass(frozen=True)
class CircleRun:
    key: str
    label: str
    run_dir: Path
    eval_profile_name: str
    gpu_id: str
    base_port: int

    @property
    def eval_profile(self) -> Path:
        return repo_path(
            Path("config/regular_insert/mjlab")
            / self.eval_profile_name
            / "eval.yaml"
        )


@dataclass(frozen=True)
class CleanTarget:
    key: str
    profile: str
    eval_profile: Path


RUNS = (
    CircleRun(
        key="circle_0p5mm",
        label="Circle V3，0.5 mm clearance，1 mm expert episode noise",
        run_dir=repo_path(
            "policy/ViTacFormer/checkpoints/regular_insert/mjlab/"
            "circle_v3_clearance_0p5mm_episode_noise_1mm_yaw0deg_fine_xy_30m/"
            "100_alltrain_v4_true_padding/0/padding_only_200k/run"
        ),
        eval_profile_name=(
            "circle_v3_clearance_0p5mm_no_observation_noise_fine_xy_il"
        ),
        gpu_id="0",
        base_port=35000,
    ),
    CircleRun(
        key="circle_2mm",
        label="Circle V2，2 mm clearance，2 mm expert episode noise",
        run_dir=repo_path(
            "policy/ViTacFormer/checkpoints/regular_insert/mjlab/"
            "circle_clearance_2mm_episode_noise_2mm_30m/"
            "100_alltrain_v4_true_padding/0/padding_only_200k/run"
        ),
        eval_profile_name="circle_clearance_2mm_no_observation_noise_il",
        gpu_id="1",
        base_port=37000,
    ),
)


def _discover(run_dir: Path) -> list[tuple[int, Path]]:
    checkpoints: list[tuple[int, Path]] = []
    for path in sorted((run_dir / "checkpoints").glob("step_*.pt")):
        checkpoints.append((int(path.stem.removeprefix("step_")), path.resolve()))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints below {run_dir}")
    return checkpoints


def _select_and_evaluate(run: CircleRun, args: argparse.Namespace) -> dict[str, Any]:
    packaged = [
        (step, _package_checkpoint(run.run_dir, step, checkpoint))
        for step, checkpoint in _discover(run.run_dir)
    ]
    by_step = dict(packaged)
    target = CleanTarget(
        key="clean",
        profile=run.eval_profile_name,
        eval_profile=run.eval_profile,
    )
    output = run.run_dir / "quick_clean_model_selection"
    screen = [
        evaluate(
            checkpoint=checkpoint,
            checkpoint_step=step,
            eval_group=target,
            output=output / "screen" / f"step_{step:08d}",
            gpu_id=run.gpu_id,
            seed_start=args.screen_seed_start,
            episodes=args.screen_episodes,
            max_steps=args.max_steps,
            workers=args.screen_workers,
            base_port=run.base_port,
            temporal_ensemble_decay=0.01,
            query_interval=5,
        )
        for step, checkpoint in packaged
    ]
    selected = min(screen, key=ranking_key)
    selected_step = int(selected["checkpoint_step"])
    checkpoint = by_step[selected_step]
    formal = evaluate(
        checkpoint=checkpoint,
        checkpoint_step=selected_step,
        eval_group=target,
        output=output / "formal_clean_100ep",
        gpu_id=run.gpu_id,
        seed_start=args.formal_seed_start,
        episodes=args.formal_episodes,
        max_steps=args.max_steps,
        workers=args.formal_workers,
        base_port=run.base_port,
        temporal_ensemble_decay=0.01,
        query_interval=5,
    )
    evaluate(
        checkpoint=checkpoint,
        checkpoint_step=selected_step,
        eval_group=target,
        output=output / "best_checkpoint_video",
        gpu_id=run.gpu_id,
        seed_start=args.video_seed_start,
        episodes=5,
        max_steps=args.max_steps,
        workers=1,
        base_port=run.base_port,
        video_policy="all",
        temporal_ensemble_decay=0.01,
        query_interval=5,
    )
    result = {
        "key": run.key,
        "label": run.label,
        "eval_profile": run.eval_profile_name,
        "selected_checkpoint_step": selected_step,
        "selected_checkpoint": str(checkpoint),
        "selection_note": "Eight checkpoints screened on five clean episodes each",
        "screen": screen,
        "formal_clean_evaluation": formal,
    }
    atomic_write_json(output / "selection.json", result)
    return result


def _write_report(results: list[dict[str, Any]], output: Path) -> None:
    lines = [
        "# Circle padding-only 200k ViTacFormer无噪声评测",
        "",
        "每个checkpoint先使用5个无噪声episode快筛，最佳checkpoint再使用新seed正式评测100次。",
        "动作执行统一为query_interval=5、temporal ensemble decay=0.01。",
        "",
        "| 实验 | 最佳step | stable success | ever success | strict stable | invalid |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        metrics = result["formal_clean_evaluation"]
        lines.append(
            f"| {result['label']} | {result['selected_checkpoint_step']:,} | "
            f"{float(metrics['stable_success_rate']):.1%} | "
            f"{float(metrics['ever_success_rate']):.1%} | "
            f"{float(metrics['stable_strict_success_rate']):.1%} | "
            f"{float(metrics['invalid_physics_rate']):.1%} |"
        )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen-episodes", type=int, default=5)
    parser.add_argument("--screen-workers", type=int, default=5)
    parser.add_argument("--screen-seed-start", type=int, default=610000)
    parser.add_argument("--formal-episodes", type=int, default=100)
    parser.add_argument("--formal-workers", type=int, default=16)
    parser.add_argument("--formal-seed-start", type=int, default=620000)
    parser.add_argument("--video-seed-start", type=int, default=630000)
    parser.add_argument("--max-steps", type=int, default=500)
    args = parser.parse_args()

    with ThreadPoolExecutor(max_workers=len(RUNS)) as executor:
        results = list(executor.map(lambda run: _select_and_evaluate(run, args), RUNS))
    report = repo_path("eval_result/vitacformer/circle_padding_200k_quick_selection")
    report.mkdir(parents=True, exist_ok=True)
    atomic_write_json(report / "summary.json", {"groups": results})
    _write_report(results, report / "summary_zh.md")
    print(f"[circle-padding-selection] complete: {report}", flush=True)


if __name__ == "__main__":
    main()
