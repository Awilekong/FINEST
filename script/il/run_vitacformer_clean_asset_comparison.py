"""Select ViTacFormer checkpoints and compare four assets in clean evaluation."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmark.common import atomic_write_json, repo_path
from policy.ViTacFormer.contract import vitacformer_artifact_group
from script.il.run_vitacformer_insert_only_noise_matrix import (
    _package_checkpoint,
    discover_checkpoints,
    evaluate,
    ranking_key,
)


@dataclass(frozen=True)
class ComparisonGroup:
    key: str
    label: str
    task_id: str
    backend: str
    training_profile: str
    clean_eval_profile: str
    gpu_id: str

    @property
    def run_dir(self) -> Path:
        return repo_path(
            Path("policy/ViTacFormer/checkpoints")
            / self.task_id
            / self.backend
            / self.training_profile
            / vitacformer_artifact_group(100)
            / "42/run"
        )

    @property
    def eval_profile(self) -> Path:
        return repo_path(
            Path("config")
            / self.task_id
            / self.backend
            / self.clean_eval_profile
            / "eval.yaml"
        )


@dataclass(frozen=True)
class CleanEvaluationTarget:
    key: str
    profile: str
    eval_profile: Path


GROUPS = {
    "usb": ComparisonGroup(
        key="usb",
        label="USB低噪声数据",
        task_id="connector_insert",
        backend="mjlab",
        training_profile=(
            "usb_a_v3_epnoise_0p5mm_yaw2deg_staged_split_gate_"
            "physicsdiag_30m"
        ),
        clean_eval_profile=(
            "usb_a_v3_no_observation_noise_staged_split_gate_physicsdiag_30m"
        ),
        gpu_id="0",
    ),
    "typec": ComparisonGroup(
        key="typec",
        label="Type-C低噪声数据",
        task_id="connector_insert",
        backend="mjlab",
        training_profile=(
            "type_c_v3_handle7p8_arc4_epnoise_0p5mm_yaw2deg_staged_typec_"
            "qacc_physicsdiag_resume10m_to30m"
        ),
        clean_eval_profile=(
            "type_c_v3_handle7p8_arc4_no_observation_noise_staged_typec_"
            "qacc_physicsdiag_30m"
        ),
        gpu_id="1",
    ),
    "circle": ComparisonGroup(
        key="circle",
        label="旧Circle 2mm（4 mm step noise）数据",
        task_id="regular_insert",
        backend="sb3",
        training_profile=(
            "circle_clearance_2mm_legacy100_stepnoise4mm_clean_eval_il"
        ),
        clean_eval_profile=(
            "circle_clearance_2mm_legacy100_stepnoise4mm_clean_eval_il"
        ),
        gpu_id="0",
    ),
    "round": ComparisonGroup(
        key="round",
        label="旧Default round数据",
        task_id="regular_insert",
        backend="sb3",
        training_profile="original_round_legacy100_clean_il",
        clean_eval_profile="original_round_legacy100_clean_il",
        gpu_id="1",
    ),
}


def _wait_for_training(groups: list[ComparisonGroup], timeout_s: float) -> None:
    started = time.monotonic()
    while True:
        pending = [
            group.key
            for group in groups
            if not (group.run_dir / "summary.json").is_file()
        ]
        if not pending:
            for group in groups:
                discover_checkpoints(group.run_dir)
            print("[clean-comparison] all training runs completed", flush=True)
            return
        if time.monotonic() - started >= timeout_s:
            raise TimeoutError(f"Timed out waiting for training: {pending}")
        print(
            f"[clean-comparison] waiting for training: {', '.join(pending)}",
            flush=True,
        )
        time.sleep(30.0)


def _select_group(
    group: ComparisonGroup,
    *,
    group_index: int,
    screen_episodes: int,
    refine_episodes: int,
    formal_episodes: int,
    workers: int,
    max_steps: int,
    base_port: int,
) -> dict[str, Any]:
    native_checkpoints = discover_checkpoints(group.run_dir)
    packaged = [
        (step, _package_checkpoint(group.run_dir, step, native))
        for step, native in native_checkpoints
    ]
    packaged_by_step = dict(packaged)
    target = CleanEvaluationTarget(
        key="clean",
        profile=group.clean_eval_profile,
        eval_profile=group.eval_profile,
    )
    output_root = group.run_dir / "clean_model_selection"
    port_root = base_port + group_index * 1000

    screen: list[dict[str, Any]] = []
    for step, checkpoint in packaged:
        screen.append(
            evaluate(
                checkpoint=checkpoint,
                checkpoint_step=step,
                eval_group=target,
                output=output_root / "screen" / f"step_{step:08d}",
                gpu_id=group.gpu_id,
                seed_start=410000,
                episodes=screen_episodes,
                max_steps=max_steps,
                workers=workers,
                base_port=port_root,
            )
        )

    finalists = sorted(screen, key=ranking_key)[:2]
    refine: list[dict[str, Any]] = []
    for candidate in finalists:
        step = int(candidate["checkpoint_step"])
        refine.append(
            evaluate(
                checkpoint=packaged_by_step[step],
                checkpoint_step=step,
                eval_group=target,
                output=output_root / "refine" / f"step_{step:08d}",
                gpu_id=group.gpu_id,
                seed_start=420000,
                episodes=refine_episodes,
                max_steps=max_steps,
                workers=workers,
                base_port=port_root,
            )
        )
    selected = min(refine, key=ranking_key)
    selected_step = int(selected["checkpoint_step"])
    selected_checkpoint = packaged_by_step[selected_step]

    formal = evaluate(
        checkpoint=selected_checkpoint,
        checkpoint_step=selected_step,
        eval_group=target,
        output=output_root / "formal_clean_100ep",
        gpu_id=group.gpu_id,
        seed_start=430000,
        episodes=formal_episodes,
        max_steps=max_steps,
        workers=workers,
        base_port=port_root,
    )
    evaluate(
        checkpoint=selected_checkpoint,
        checkpoint_step=selected_step,
        eval_group=target,
        output=output_root / "best_checkpoint_video",
        gpu_id=group.gpu_id,
        seed_start=440000,
        episodes=5,
        max_steps=max_steps,
        workers=1,
        base_port=port_root,
        video_policy="all",
    )
    result = {
        "key": group.key,
        "label": group.label,
        "training_profile": group.training_profile,
        "clean_eval_profile": group.clean_eval_profile,
        "selected_checkpoint_step": selected_step,
        "selected_checkpoint": str(selected_checkpoint),
        "screen": screen,
        "refine": refine,
        "formal_clean_evaluation": formal,
    }
    atomic_write_json(output_root / "selection.json", result)
    return result


def _write_report(results: list[dict[str, Any]], output: Path) -> None:
    lines = [
        "# ViTacFormer四资产无噪声对比",
        "",
        "四组均使用当前ViTacFormer v4、100条expert数据、seed 42和50k updates。",
        "每5k checkpoint先在无噪声环境筛选，top-2复评后用新seed正式评测100次。",
        "",
        "| 数据/资产 | 最佳step | stable success | invalid | action越界episode | 成功平均步数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        metrics = result["formal_clean_evaluation"]
        mean_steps = metrics.get("successful_mean_steps_to_stable_success")
        mean_text = "-" if mean_steps is None else f"{float(mean_steps):.1f}"
        lines.append(
            "| {label} | {step} | {success:.1%} | {invalid:.1%} | "
            "{out_of_range:.1%} | {mean_steps} |".format(
                label=result["label"],
                step=result["selected_checkpoint_step"],
                success=float(metrics["stable_success_rate"]),
                invalid=float(metrics["invalid_physics_rate"]),
                out_of_range=float(metrics["action_out_of_range_episode_rate"]),
                mean_steps=mean_text,
            )
        )
    lines.extend(
        [
            "",
            "解释时需同时比较regular与connector，并结合invalid和action越界，不能只按success率把差异归因于资产几何。",
            "",
        ]
    )
    output.write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    selected_groups = [GROUPS[key] for key in args.groups]
    if args.wait_for_training:
        _wait_for_training(selected_groups, args.wait_timeout_hours * 3600.0)

    lane_zero = [group for group in selected_groups if group.gpu_id == "0"]
    lane_one = [group for group in selected_groups if group.gpu_id == "1"]
    indexed = {group.key: index for index, group in enumerate(selected_groups)}

    def run_lane(groups: list[ComparisonGroup]) -> list[dict[str, Any]]:
        return [
            _select_group(
                group,
                group_index=indexed[group.key],
                screen_episodes=args.screen_episodes,
                refine_episodes=args.refine_episodes,
                formal_episodes=args.formal_episodes,
                workers=args.workers,
                max_steps=args.max_steps,
                base_port=args.base_port,
            )
            for group in groups
        ]

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run_lane, lane) for lane in (lane_zero, lane_one)]
        results = [result for future in futures for result in future.result()]
    results.sort(key=lambda result: args.groups.index(result["key"]))

    report_root = repo_path(args.report_root)
    report_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(report_root / "summary.json", {"groups": results})
    _write_report(results, report_root / "summary_zh.md")
    print(f"[clean-comparison] complete: {report_root}", flush=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=tuple(GROUPS),
        default=list(GROUPS),
    )
    parser.add_argument("--wait-for-training", action="store_true")
    parser.add_argument("--wait-timeout-hours", type=float, default=12.0)
    parser.add_argument("--screen-episodes", type=int, default=20)
    parser.add_argument("--refine-episodes", type=int, default=100)
    parser.add_argument("--formal-episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--base-port", type=int, default=15000)
    parser.add_argument(
        "--report-root",
        type=Path,
        default=Path("eval_result/vitacformer/clean_asset_comparison_alltrain_v4"),
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    counts = (
        args.wait_timeout_hours,
        args.screen_episodes,
        args.refine_episodes,
        args.formal_episodes,
        args.workers,
        args.max_steps,
    )
    if min(counts) <= 0:
        raise SystemExit("All counts and timeouts must be positive")
    run(args)


if __name__ == "__main__":
    main()
