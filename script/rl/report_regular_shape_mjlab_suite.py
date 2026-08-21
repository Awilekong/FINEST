from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from script.rl.verify_regular_shape_mjlab_suite import (
    LOG_ROOT,
    MILESTONE_ITERATIONS,
    ROOT,
    combined_rollout_plot_path,
    profile_assets,
)

PHYSICS_REASON = re.compile(r"\| reason (.+)$")
REASON_COUNT = re.compile(r"([a-z_]+)=(\d+)")
SHAPE_LABELS = {
    "circle": "Circle",
    "square": "Square",
    "triangle": "Triangle",
    "pentagon": "Pentagon",
    "octagon": "Octagon",
}
MILESTONE_LABELS = ("5M", "10M", "15M", "20M", "25M", "26M", "27M", "28M", "29M", "30M")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _only_run(profile: str) -> Path:
    runs = sorted(path for path in (LOG_ROOT / profile).iterdir() if path.is_dir())
    if len(runs) != 1:
        raise RuntimeError(f"Expected one run for {profile}, found {len(runs)}")
    return runs[0]


def _doc_link(path: Path, label: str) -> str:
    relative = path.resolve().relative_to(ROOT)
    return f"[{label}](../{relative.as_posix()})"


def parse_physics_reasons(text: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for line in text.splitlines():
        if not line.startswith("[PHYSICS] WARNING"):
            continue
        match = PHYSICS_REASON.search(line)
        if match is None:
            continue
        for reason, count in REASON_COUNT.findall(match.group(1)):
            counts[reason] += int(count)
    return counts


def _profile_record(profile: str) -> dict[str, Any]:
    shape = profile.split("_", 1)[0]
    run = _only_run(profile)
    selection_path = run / "model_selection" / "selection.json"
    best_eval_path = run / "best_gpu_eval.json"
    best_video_dir = run / "model_selection" / "best_checkpoint_video"
    video_summary_path = best_video_dir / "summary.json"
    required = (
        selection_path,
        best_eval_path,
        video_summary_path,
        best_video_dir / "trained_front.mp4",
        best_video_dir / "trained_wrist.mp4",
        run / "rollout_success.csv",
        run / "rollout_success.png",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"Missing final artifacts for {profile}: {missing}")
    selection = _load_json(selection_path)
    if selection.get("provisional") is not False:
        raise RuntimeError(f"Model selection is provisional for {profile}")
    best_eval = _load_json(best_eval_path)
    video = _load_json(video_summary_path)
    launch_log = LOG_ROOT / "launch_logs" / f"{profile}.log"
    launch_text = launch_log.read_text(encoding="utf-8", errors="replace")
    reasons = parse_physics_reasons(launch_text)
    return {
        "shape": shape,
        "label": SHAPE_LABELS[shape],
        "profile": profile,
        "run": run,
        "selection": selection,
        "selection_path": selection_path,
        "best_eval": best_eval,
        "video": video,
        "video_dir": best_video_dir,
        "video_summary_path": video_summary_path,
        "physics_reasons": reasons,
        "epa_warning_count": launch_text.count("EPA horizon"),
    }


def _percent(value: float) -> str:
    return f"{100.0 * float(value):.2f}%"


def _failure_counts(summary: dict[str, Any]) -> tuple[int, int, int, int, int]:
    reasons = summary["failure_reason_counts"]
    successes = int(summary["successes"])
    episodes = int(summary["episodes"])
    xy = int(reasons.get("xy_not_aligned", 0))
    not_inserted = int(reasons.get("not_fully_inserted", 0))
    invalid = int(reasons.get("invalid_physics", 0))
    return successes, episodes - successes, xy, not_inserted, invalid


def _milestone_eval_lines(records: list[dict[str, Any]]) -> list[str]:
    lines = [
        "### 1.1 训练中正式评测",
        "",
        "每个单元格为 `success / invalid`，均来自 256 个完整 episode。",
        "",
        "| Steps | " + " | ".join(record["label"] for record in records) + " |",
        "| ---: | " + " | ".join("---:" for _ in records) + " |",
    ]
    for label, iteration in zip(
        MILESTONE_LABELS, MILESTONE_ITERATIONS, strict=True
    ):
        values = []
        for record in records:
            summary = _load_json(
                record["run"]
                / "gpu_eval"
                / f"iteration_{iteration:05d}"
                / "summary.json"
            )
            values.append(
                f"{_percent(summary['success_rate'])} / "
                f"{_percent(summary['invalid_physics_rate'])}"
            )
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    return lines + [""]


def build_report(*, episode_noise_mm: int) -> str:
    verification_path = (
        LOG_ROOT
        / f"regular_shape_episode_noise_{episode_noise_mm}mm_30m_verification.json"
    )
    if not verification_path.is_file():
        raise RuntimeError(f"Missing suite verification: {verification_path}")
    verification = _load_json(verification_path)
    if verification.get("status") != "verified":
        raise RuntimeError(f"Suite is not verified: {verification_path}")
    records = [_profile_record(profile) for profile in profile_assets(episode_noise_mm)]
    evaluation_widths = {
        int(width)
        for record in records
        for width in record["selection"].get(
            "evaluation_num_envs", [record["best_eval"]["num_envs"]]
        )
    }
    combined_plot = combined_rollout_plot_path(episode_noise_mm)
    if not combined_plot.is_file():
        raise RuntimeError(f"Missing combined rollout plot: {combined_plot}")

    lines = [
        f"# Regular Shape MJLab {episode_noise_mm} mm Episode Noise 30M 实验总结",
        "",
        f"更新时间：{datetime.now(tz=UTC).date().isoformat()}",
        "",
        "## 1. 实验范围",
        "",
        "五个 regular-shape 资产（Circle、Square、Triangle、Pentagon、Octagon）",
        f"均使用 2 mm clearance、socket position 每轴 {episode_noise_mm} mm episode bias、",
        "0 mm step noise 和 30M environment steps。训练使用 MJLab / MuJoCo-Warp /",
        "RSL-RL PPO；每个资产在单张 GPU 上运行 256 个并行环境，两张 GPU 并行调度资产。",
        "MuJoCo EPA horizon 为 64。每 1M 保存 checkpoint；训练中的 5/10/15/20/25M",
        "以及 26/27/28/29/30M 节点均执行 256-episode eval 并录制 5-episode 视频。",
        "",
        "## 2. Model selection",
        "",
        "每个资产比较 31 个 checkpoint，每个 checkpoint 使用 256 个完整 episode。",
        (
            "所有候选统一使用 "
            f"{next(iter(evaluation_widths))} 个并行评测环境。"
            if len(evaluation_widths) == 1
            else "候选评测并行度详见各 selection.json。"
        ),
        (
            "并行度基准使用Circle `model_217.pt`：64-env完成256 episodes耗时"
            "127.7秒，32-env耗时269.9秒；256-env因单环境invalid触发255个peer"
            "截断而出现严重有效样本浪费。同卡并发两个64-env进程在两分钟内合计"
            "完成128个有效episode，单进程同期完成130个，也没有吞吐收益；因此最终"
            "采用每张卡一个64-env评测进程。"
            if evaluation_widths == {64}
            else ""
        ),
        "排序依据依次为 success rate、较低 invalid rate、较高 mean return；完全相同保留",
        "更早 checkpoint。",
        "",
        "| 资产 | 最佳 checkpoint | Steps | Success | Invalid | Mean return | Rollout success |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    selection_index = lines.index("## 2. Model selection")
    lines[selection_index:selection_index] = _milestone_eval_lines(records)
    for record in records:
        selection = record["selection"]
        checkpoint = Path(selection["selected_checkpoint"]).name
        rollout = selection.get("selected_rollout_success_rate")
        rollout_text = "—" if rollout is None else _percent(rollout)
        lines.append(
            f"| {record['label']} | `{checkpoint}` | "
            f"{int(selection['selected_checkpoint_timesteps']):,} | "
            f"{_percent(selection['selected_eval_success_rate'])} | "
            f"{_percent(selection['selected_eval_invalid_physics_rate'])} | "
            f"{float(selection['selected_eval_mean_episode_return']):.2f} | "
            f"{rollout_text} |"
        )
    lines.extend(["", "选择记录：", ""])
    for record in records:
        lines.append(
            f"- {record['label']}: "
            f"{_doc_link(record['selection_path'], 'selection.json')}"
        )
    lines.extend(
        [
            "",
            "综合 rollout success 曲线："
            + _doc_link(combined_plot, combined_plot.name) + "。",
            "",
            "## 3. 最佳 checkpoint 视频",
            "",
            "每个最佳 checkpoint 使用 seed 200000 补录 5 个连续 episode；front/wrist",
            "均为 640×640、50 FPS，episode 提前结束时不补帧。视频中的 5 次 success",
            "仅用于观看，不替代上一节的 256-episode 正式评测。",
            "",
            "| 资产 | 5-episode success | Invalid | Front | Wrist | Summary |",
            "| --- | ---: | ---: | --- | --- | --- |",
        ]
    )
    for record in records:
        video = record["video"]
        directory = record["video_dir"]
        lines.append(
            f"| {record['label']} | {_percent(video['success_rate'])} | "
            f"{_percent(video['invalid_physics_rate'])} | "
            f"{_doc_link(directory / 'trained_front.mp4', 'front')} | "
            f"{_doc_link(directory / 'trained_wrist.mp4', 'wrist')} | "
            f"{_doc_link(record['video_summary_path'], 'summary')} |"
        )

    lines.extend(
        [
            "",
            "## 4. 最佳模型失败分解",
            "",
            "以下来自最佳 checkpoint 的 256-episode 正式评测。",
            "",
            "| 资产 | 成功 | 失败 | XY 未对准 | 未完全插入 | Invalid failure |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    failure_totals = [0, 0, 0, 0, 0]
    for record in records:
        counts = _failure_counts(record["best_eval"])
        failure_totals = [a + b for a, b in zip(failure_totals, counts, strict=True)]
        lines.append(f"| {record['label']} | " + " | ".join(map(str, counts)) + " |")
    lines.append("| 合计 | " + " | ".join(map(str, failure_totals)) + " |")
    failure_count = failure_totals[1]
    xy_share = 0.0 if failure_count == 0 else failure_totals[2] / failure_count
    lines.extend(
        [
            "",
            f"XY 未对准占正式评测失败的 {_percent(xy_share)}。",
            "",
            "### 4.1 代表性失败视频",
            "",
            "Square、Triangle、Octagon 可从最佳 checkpoint 稳定复现失败；Circle 和",
            "Pentagon 的最佳 checkpoint 在各 1000 次单环境搜索上限内未找到失败，",
            "因此两者使用约 1M steps 的 `model_31.pt` 展示训练期代表性失败。这里的",
            "视频只用于定性检查，不替代上表的最佳模型 256-episode 统计。",
            "",
            "| 资产 | Checkpoint | 是否最佳 | 原因 | Front | Wrist | Summary |",
            "| --- | ---: | ---: | --- | --- | --- | --- |",
        ]
    )
    for record in records:
        verified = verification["profiles"][record["profile"]]["failure_videos"]
        summary_path = Path(verified["summary"])
        summary = _load_json(summary_path)
        failure = summary["failures"][0]
        lines.append(
            f"| {record['label']} | `{Path(verified['checkpoint']).name}` | "
            f"{'是' if verified['is_selected_checkpoint'] else '否'} | "
            f"`{failure['failure_reason']}` | "
            f"{_doc_link(Path(failure['videos']['front']), 'front')} | "
            f"{_doc_link(Path(failure['videos']['wrist']), 'wrist')} | "
            f"{_doc_link(summary_path, 'summary')} |"
        )
    lines.extend(
        [
            "",
            "## 5. 训练期 invalid physics",
            "",
            "| 资产 | qacc limit | Peg tilt | Grasp separation | Invalid 合计 | EPA warnings | qacc / 1M steps |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    reason_totals: Counter[str] = Counter()
    for record in records:
        reasons = record["physics_reasons"]
        reason_totals.update(reasons)
        invalid = sum(reasons.values())
        lines.append(
            f"| {record['label']} | {reasons['qacc_limit']} | "
            f"{reasons['peg_tilt']} | {reasons['grasp_separation']} | {invalid} | "
            f"{record['epa_warning_count']} | {reasons['qacc_limit'] / 30.0:.2f} |"
        )
    lines.append(
        f"| 合计 | {reason_totals['qacc_limit']} | {reason_totals['peg_tilt']} | "
        f"{reason_totals['grasp_separation']} | {sum(reason_totals.values())} | "
        f"{sum(record['epa_warning_count'] for record in records)} | — |"
    )

    max_force = max(float(r["best_eval"].get("max_wrist_force_n", 0.0)) for r in records)
    force_nonzero = sum(
        float(r["best_eval"].get("reward_force_limit_mean", 0.0)) != 0.0
        for r in records
    )
    lines.extend(
        [
            "",
            "peer truncation 是同一 rank 中 emergency reset 导致的同步截断，不应作为",
            "独立 physics failure 重复计数。",
            "",
            "## 6. Reward 与观测",
            "",
            "五个资产使用相同的 `factory_v1` / `tacinsert` reward：XY 和 Z distance",
            "reward、action penalty、action-gradient penalty、55%/90%/success milestone，",
            "以及 `-0.01 * max(||F_wrist|| - 30 N, 0)^2` force penalty；orientation",
            "reward 和 XY/Z progress reward 关闭。",
            "",
            "Actor 为 27 维观测：相对观测 socket top 的 fingertip position、fingertip",
            "quaternion、peg/socket symmetry yaw phase sin/cos、末端线/角速度、tare +",
            "EMA wrist wrench、previous action。Critic 使用 71 维 privileged state。",
            "",
            (
                f"五个最佳模型正式评测中的最大腕力为 {max_force:.2f} N；"
                f"其中 {force_nonzero}/5 个模型的平均 force-penalty reward 非零。"
            ),
            "",
            "## 7. 结论",
            "",
            f"本轮 2 mm clearance / {episode_noise_mm} mm episode noise 的五资产训练、",
            "训练中评测、全 checkpoint model selection、最佳模型视频和完整性验证均已完成。",
            "Model selection 表和失败分解表是最终结论的权威数值来源。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the regular-shape result report.")
    parser.add_argument("--episode-noise-mm", type=int, choices=(2, 4), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or (
        ROOT
        / "docs"
        / f"regular_shape_mjlab_episode_noise_{args.episode_noise_mm}mm_30m_results.md"
    )
    report = build_report(episode_noise_mm=int(args.episode_noise_mm))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
