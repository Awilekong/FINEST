"""Run current ViTacFormer selection/evaluation for Circle V3 1 mm data."""

from __future__ import annotations

import argparse

from benchmark.common import atomic_write_json, repo_path
from script.il.run_vitacformer_clean_asset_comparison import (
    ComparisonGroup,
    _select_group,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-id", default="1")
    parser.add_argument("--base-port", type=int, default=28000)
    args = parser.parse_args()
    profile = "circle_v3_clearance_0p5mm_episode_noise_1mm_yaw0deg_fine_xy_30m"
    group = ComparisonGroup(
        key="circle_v3",
        label="Circle V3 0.5mm clearance / 1mm episode noise",
        task_id="regular_insert",
        backend="mjlab",
        training_profile=profile,
        clean_eval_profile="circle_v3_clearance_0p5mm_no_observation_noise_fine_xy_il",
        gpu_id=args.gpu_id,
    )
    result = _select_group(
        group,
        group_index=0,
        screen_episodes=20,
        refine_episodes=100,
        formal_episodes=100,
        workers=4,
        max_steps=500,
        base_port=args.base_port,
    )
    report = repo_path("eval_result/vitacformer/circle_v3_1mm_asset_control")
    report.mkdir(parents=True, exist_ok=True)
    atomic_write_json(report / "summary.json", result)
    formal = result["formal_clean_evaluation"]
    (report / "summary_zh.md").write_text(
        "# 当前 ViTacFormer / Circle V3 资产对照\n\n"
        f"- 最佳 checkpoint：{result['selected_checkpoint_step']}\n"
        f"- 零噪声 stable success：{formal['stable_success_count']}/100\n"
        f"- invalid：{formal['invalid_physics_count']}/100\n"
        "- 动作执行：query_interval=5，decay=0.01\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
