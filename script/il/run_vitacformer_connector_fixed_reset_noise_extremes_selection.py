"""Select and formally evaluate four fixed-reset ViTacFormer experiments."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from benchmark.common import atomic_write_json, repo_path
from script.il.run_vitacformer_fixed_reset_selection import (
    EvalTarget,
    Experiment,
    _select,
)

DATASET = "100_alltrain_v4"


def _experiment(
    *,
    key: str,
    label: str,
    profile: str,
    gpu_id: str,
    base_port: int,
) -> Experiment:
    return Experiment(
        key=key,
        label=label,
        implementation="ViTacFormer",
        run_dir=repo_path(
            Path("policy/ViTacFormer/checkpoints/connector_insert/mjlab")
            / profile
            / DATASET
            / "0/run"
        ),
        eval_target=EvalTarget(
            key=key,
            profile=profile,
            eval_profile=repo_path(
                Path("config/connector_insert/mjlab") / profile / "eval.yaml"
            ),
        ),
        gpu_id=gpu_id,
        base_port=base_port,
    )


EXPERIMENTS = (
    _experiment(
        key="usb_zero",
        label="USB：无观测噪声",
        profile=(
            "usb_a_v3_no_observation_noise_"
            "fixed_peg_socket_v1_tip28_yaw30"
        ),
        gpu_id="0",
        base_port=51000,
    ),
    _experiment(
        key="usb_high",
        label="USB：1 mm / 2°高噪声",
        profile=(
            "usb_a_v3_epnoise_1mm_yaw2deg_"
            "fixed_peg_socket_v1_tip28_yaw30"
        ),
        gpu_id="0",
        base_port=52000,
    ),
    _experiment(
        key="typec_zero",
        label="Type-C：无观测噪声",
        profile=(
            "type_c_v3_no_observation_noise_"
            "fixed_peg_socket_v1_tip28_yaw30"
        ),
        gpu_id="1",
        base_port=53000,
    ),
    _experiment(
        key="typec_high",
        label="Type-C：1 mm / 2°高噪声",
        profile=(
            "type_c_v3_epnoise_1mm_yaw2deg_"
            "fixed_peg_socket_v1_tip28_yaw30"
        ),
        gpu_id="1",
        base_port=54000,
    ),
)


def _write_report(results: list[dict[str, Any]], output: Path) -> None:
    lines = [
        "# USB / Type-C 新reset协议 ViTacFormer Model Selection",
        "",
        (
            "每个实验训练200K optimizer steps，每5K保存一个可评测checkpoint，"
            "每25K保存完整训练状态。"
        ),
        (
            "Model selection对全部40个checkpoint各进行5个episode快筛，"
            "前3名各进行20个新seed episode复评。"
        ),
        "最佳checkpoint进行100个新seed正式评测，并额外录制5个episode视频。",
        "动作执行统一使用receding horizon：每步重新预测，只执行最新chunk[0]。",
        "",
        (
            "| 实验 | 最佳step | Stable success | Ever success | "
            "Stable strict | Invalid | Action越界episode | 视频成功 |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        metrics = result["formal_evaluation"]
        video = result["video_evaluation"]
        lines.append(
            f"| {result['label']} | {result['selected_checkpoint_step']:,} | "
            f"{float(metrics['stable_success_rate']):.1%} | "
            f"{float(metrics['ever_success_rate']):.1%} | "
            f"{float(metrics['stable_strict_success_rate']):.1%} | "
            f"{float(metrics['invalid_physics_rate']):.1%} | "
            f"{float(metrics['action_out_of_range_episode_rate']):.1%} | "
            f"{int(video['stable_success_count'])}/{int(video['episodes'])} |"
        )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen-episodes", type=int, default=5)
    parser.add_argument("--screen-workers", type=int, default=5)
    parser.add_argument("--screen-seed-start", type=int, default=810000)
    parser.add_argument("--refine-top-k", type=int, default=3)
    parser.add_argument("--refine-episodes", type=int, default=20)
    parser.add_argument("--refine-workers", type=int, default=8)
    parser.add_argument("--refine-seed-start", type=int, default=820000)
    parser.add_argument("--formal-episodes", type=int, default=100)
    parser.add_argument("--formal-workers", type=int, default=8)
    parser.add_argument("--formal-seed-start", type=int, default=830000)
    parser.add_argument("--video-episodes", type=int, default=5)
    parser.add_argument("--video-seed-start", type=int, default=840000)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument(
        "--execution-strategy",
        choices=("temporal_ensemble", "receding_horizon"),
        default="receding_horizon",
    )
    parser.add_argument("--temporal-ensemble-decay", type=float, default=0.01)
    parser.add_argument("--query-interval", type=int, default=1)
    parser.add_argument(
        "--selection-dir-name",
        default="model_selection_receding_horizon",
    )
    args = parser.parse_args()

    by_gpu = {
        gpu_id: tuple(item for item in EXPERIMENTS if item.gpu_id == gpu_id)
        for gpu_id in ("0", "1")
    }

    def select_gpu(items: tuple[Experiment, ...]) -> list[dict[str, Any]]:
        return [_select(item, args) for item in items]

    with ThreadPoolExecutor(max_workers=2) as executor:
        batches = list(executor.map(select_gpu, by_gpu.values()))
    results = [result for batch in batches for result in batch]
    output = repo_path(
        "eval_result/vitacformer/"
        "connector_fixed_reset_noise_extremes_selection_receding_horizon"
    )
    output.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output / "summary.json", {"experiments": results})
    _write_report(results, output / "summary_zh.md")
    print(f"[connector-fixed-reset-selection] complete: {output}", flush=True)


if __name__ == "__main__":
    main()
