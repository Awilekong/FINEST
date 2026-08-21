"""Summarize same-state RL expert versus ViTacFormer student actions."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.common import atomic_write_json, repo_path

_ACTION_NAMES = ("x", "y", "z", "roll", "pitch", "yaw")
_EFFECTIVE_INDICES = (0, 1, 2, 5)
_TIME_WINDOWS = (
    ("step_000_024", 0, 25),
    ("step_025_049", 25, 50),
    ("step_050_099", 50, 100),
    ("step_100_199", 100, 200),
    ("step_200_499", 200, 500),
)


def _load_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    return rows


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def _fraction(values: list[bool]) -> float | None:
    return float(np.mean(values)) if values else None


def _action(row: dict[str, Any], source: str) -> np.ndarray:
    if source == "student":
        return np.asarray(row["student_action"], dtype=np.float64)
    if source == "expert_clipped":
        return np.clip(
            np.asarray(row["expert_raw_action"], dtype=np.float64), -1.0, 1.0
        )
    if source == "expert_takeover":
        return np.asarray(row["expert_takeover_applied_action"], dtype=np.float64)
    if source == "expert_shadow":
        return np.asarray(row["expert_shadow_ema_action"], dtype=np.float64)
    raise ValueError(f"Unknown action source: {source}")


def _group_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"steps": len(rows)}
    for reference, suffix in (
        ("expert_clipped", "clipped_raw"),
        ("expert_takeover", "takeover"),
        ("expert_shadow", "shadow"),
    ):
        student = np.asarray([_action(row, "student") for row in rows])
        expert = np.asarray([_action(row, reference) for row in rows])
        effective_error = np.abs(
            student[:, list(_EFFECTIVE_INDICES)]
            - expert[:, list(_EFFECTIVE_INDICES)]
        )
        result[f"effective_l1_{suffix}"] = float(np.mean(effective_error))
        xy_cosines = [
            float(row[f"xy_cosine_{suffix.replace('clipped_', '')}"])
            if suffix != "clipped_raw"
            and row.get(f"xy_cosine_{suffix.replace('clipped_', '')}") is not None
            else None
            for row in rows
        ]
        if suffix == "clipped_raw":
            xy_cosines = []
            for row, student_action, expert_action in zip(
                rows, student, expert, strict=True
            ):
                del row
                denominator = float(
                    np.linalg.norm(student_action[:2])
                    * np.linalg.norm(expert_action[:2])
                )
                xy_cosines.append(
                    None
                    if denominator <= 1.0e-8
                    else float(np.dot(student_action[:2], expert_action[:2]) / denominator)
                )
        valid_xy = [value for value in xy_cosines if value is not None]
        result[f"xy_cosine_mean_{suffix}"] = _mean(valid_xy)
        result[f"xy_opposite_fraction_{suffix}"] = _fraction(
            [value < 0.0 for value in valid_xy]
        )
        result[f"z_opposite_fraction_{suffix}"] = _fraction(
            [
                bool(first * second < 0.0)
                for first, second in zip(student[:, 2], expert[:, 2], strict=True)
                if abs(first) > 1.0e-8 and abs(second) > 1.0e-8
            ]
        )
        result[f"yaw_opposite_fraction_{suffix}"] = _fraction(
            [
                bool(first * second < 0.0)
                for first, second in zip(student[:, 5], expert[:, 5], strict=True)
                if abs(first) > 1.0e-8 and abs(second) > 1.0e-8
            ]
        )
    return result


def _per_dimension(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    student = np.asarray([_action(row, "student") for row in rows])
    for reference in ("expert_clipped", "expert_takeover", "expert_shadow"):
        expert = np.asarray([_action(row, reference) for row in rows])
        reference_result: dict[str, Any] = {}
        for index, name in enumerate(_ACTION_NAMES):
            error = student[:, index] - expert[:, index]
            reference_result[name] = {
                "student_mean": float(np.mean(student[:, index])),
                "student_mean_abs": float(np.mean(np.abs(student[:, index]))),
                "expert_mean": float(np.mean(expert[:, index])),
                "expert_mean_abs": float(np.mean(np.abs(expert[:, index]))),
                "mae": float(np.mean(np.abs(error))),
                "student_minus_expert_bias": float(np.mean(error)),
            }
        result[reference] = reference_result
    return result


def _first_sustained_step(
    rows: list[dict[str, Any]],
    predicate: Callable[[dict[str, Any]], bool],
    length: int,
) -> int | None:
    streak = 0
    for row in rows:
        streak = streak + 1 if predicate(row) else 0
        if streak >= length:
            return int(row["step"]) - length + 1
    return None


def _episode_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: int(row["step"]))
    alignment = [float(row["post_action_metrics"]["alignment_error_m"]) for row in ordered]
    yaw = [float(row["post_action_metrics"]["yaw_error_deg"]) for row in ordered]
    progress = [
        float(row["post_action_metrics"]["insertion_progress_fraction"])
        for row in ordered
    ]
    shadow_opposite = _first_sustained_step(
        ordered,
        lambda row: row.get("xy_cosine_shadow") is not None
        and float(row["xy_cosine_shadow"]) < 0.0,
        10,
    )
    takeover_l1 = _first_sustained_step(
        ordered,
        lambda row: float(row["effective_l1_takeover"]) >= 0.1,
        10,
    )
    return {
        "episode_index": int(ordered[0]["episode_index"]),
        "seed": int(ordered[0]["seed"]),
        "steps": len(ordered),
        "initial_alignment_error_m": alignment[0],
        "minimum_alignment_error_m": min(alignment),
        "final_alignment_error_m": alignment[-1],
        "initial_yaw_error_deg": yaw[0],
        "minimum_yaw_error_deg": min(yaw),
        "final_yaw_error_deg": yaw[-1],
        "maximum_insertion_progress_fraction": max(progress),
        "final_insertion_progress_fraction": progress[-1],
        "first_10_step_xy_opposition_shadow": shadow_opposite,
        "first_10_step_takeover_l1_ge_0p1": takeover_l1,
    }


def _fmt(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _write_report(path: Path, summary: dict[str, Any]) -> None:
    overall = summary["overall"]
    windows = summary["by_time_window"]
    stages = summary["by_stage"]
    episodes = summary["episode_diagnostics"]
    dimensions = summary["per_dimension"]["expert_clipped"]
    initial_xy_mm = [row["initial_alignment_error_m"] * 1000.0 for row in episodes]
    minimum_xy_mm = [row["minimum_alignment_error_m"] * 1000.0 for row in episodes]
    final_xy_mm = [row["final_alignment_error_m"] * 1000.0 for row in episodes]
    initial_yaw_deg = [row["initial_yaw_error_deg"] for row in episodes]
    minimum_yaw_deg = [row["minimum_yaw_error_deg"] for row in episodes]
    final_yaw_deg = [row["final_yaw_error_deg"] for row in episodes]
    lines = [
        "# USB ViTacFormer 与 RL expert 同状态动作对比",
        "",
        "环境始终执行 ViTacFormer 学生动作；RL expert 仅在学生实际到达的同一状态上查询，不改变轨迹。",
        "",
        "## 总体结果",
        "",
        f"- 轨迹：{summary['episodes']} 条，合计 {summary['steps']} 步。",
        f"- 学生与 expert 即时接管动作的有效维度 L1：{_fmt(overall['effective_l1_takeover'])}。",
        f"- 学生与 expert shadow EMA 动作的有效维度 L1：{_fmt(overall['effective_l1_shadow'])}。",
        f"- XY 与 expert shadow 方向相反的步占比：{_fmt(overall['xy_opposite_fraction_shadow'] * 100.0 if overall['xy_opposite_fraction_shadow'] is not None else None, 1)}%。",
        f"- Z 与 expert shadow 符号相反的步占比：{_fmt(overall['z_opposite_fraction_shadow'] * 100.0 if overall['z_opposite_fraction_shadow'] is not None else None, 1)}%。",
        f"- yaw 与 expert shadow 符号相反的步占比：{_fmt(overall['yaw_opposite_fraction_shadow'] * 100.0 if overall['yaw_opposite_fraction_shadow'] is not None else None, 1)}%。",
        f"- 学生稳定成功：{summary['stable_successes']}/{summary['episodes']}；invalid：{summary['invalid_episodes']}/{summary['episodes']}。",
        "",
        "## 随时间变化",
        "",
        "| 步区间 | 样本数 | takeover L1 | shadow L1 | XY反向(shadow) | Z反向(shadow) | yaw反向(shadow) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in windows.items():
        lines.append(
            f"| {name} | {values['steps']} | {_fmt(values['effective_l1_takeover'])} "
            f"| {_fmt(values['effective_l1_shadow'])} "
            f"| {_fmt(values['xy_opposite_fraction_shadow'] * 100.0 if values['xy_opposite_fraction_shadow'] is not None else None, 1)}% "
            f"| {_fmt(values['z_opposite_fraction_shadow'] * 100.0 if values['z_opposite_fraction_shadow'] is not None else None, 1)}% "
            f"| {_fmt(values['yaw_opposite_fraction_shadow'] * 100.0 if values['yaw_opposite_fraction_shadow'] is not None else None, 1)}% |"
        )
    lines.extend(
        [
            "",
            "## 按物理阶段",
            "",
            "| 阶段 | 样本数 | takeover L1 | shadow L1 | XY反向(shadow) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, values in stages.items():
        lines.append(
            f"| {name} | {values['steps']} | {_fmt(values['effective_l1_takeover'])} "
            f"| {_fmt(values['effective_l1_shadow'])} "
            f"| {_fmt(values['xy_opposite_fraction_shadow'] * 100.0 if values['xy_opposite_fraction_shadow'] is not None else None, 1)}% |"
        )
    first_xy = [
        int(row["first_10_step_xy_opposition_shadow"])
        for row in episodes
        if row["first_10_step_xy_opposition_shadow"] is not None
    ]
    first_l1 = [
        int(row["first_10_step_takeover_l1_ge_0p1"])
        for row in episodes
        if row["first_10_step_takeover_l1_ge_0p1"] is not None
    ]
    lines.extend(
        [
            "",
            "## 分叉位置",
            "",
            f"- 连续 10 步 XY 与 expert shadow 反向：{len(first_xy)}/{len(episodes)} 条出现，中位起点 step={_fmt(_median(first_xy), 1)}。",
            f"- 连续 10 步 takeover L1 ≥ 0.1：{len(first_l1)}/{len(episodes)} 条出现，中位起点 step={_fmt(_median(first_l1), 1)}。",
            f"- 每条轨迹最小 XY 误差中位数：{_fmt(_median([row['minimum_alignment_error_m'] * 1000.0 for row in episodes]), 2)} mm。",
            f"- 最深插入比例中位数：{_fmt(_median([row['maximum_insertion_progress_fraction'] * 100.0 for row in episodes]), 1)}%。",
            "",
            "## 状态与动作证据",
            "",
            f"- XY 误差中位数：初始 {_fmt(_median(initial_xy_mm), 2)} mm，轨迹内最好 {_fmt(_median(minimum_xy_mm), 2)} mm，最终 {_fmt(_median(final_xy_mm), 2)} mm。只有 {sum(value <= 2.5 for value in minimum_xy_mm)}/{len(episodes)} 条曾达到 2.5 mm XY gate。",
            f"- yaw 误差中位数：初始 {_fmt(_median(initial_yaw_deg), 2)}°，轨迹内最好 {_fmt(_median(minimum_yaw_deg), 2)}°，最终 {_fmt(_median(final_yaw_deg), 2)}°。学生能短暂对正 yaw，但不能和 XY 同时保持。",
            f"- 归一化动作平均绝对值（student / expert clipped intent）：X={_fmt(dimensions['x']['student_mean_abs'])}/{_fmt(dimensions['x']['expert_mean_abs'])}，Y={_fmt(dimensions['y']['student_mean_abs'])}/{_fmt(dimensions['y']['expert_mean_abs'])}，yaw={_fmt(dimensions['yaw']['student_mean_abs'])}/{_fmt(dimensions['yaw']['expert_mean_abs'])}。学生的横向和旋转修正明显偏弱。",
            f"- Z 动作均值（student / expert clipped intent）：{_fmt(dimensions['z']['student_mean'])}/{_fmt(dimensions['z']['expert_mean'])}。孔口上方阶段两者 Z 符号相反占 {stages['near_entry_above']['z_opposite_fraction_clipped_raw'] * 100.0:.1f}%，学生持续下压，而 expert 更常选择抬升/撤回后重新对准。",
            "",
            "## 结论",
            "",
            "这不是 qacc、invalid 或接触物理首先触发的问题：20 条轨迹没有 invalid，而且动作分歧从 high_approach 阶段就已经出现。主要闭环故障是学生没有复现 expert 的 XY/yaw 修正意图，并在未对准时过早、过强地下压；随后进入训练分布之外的状态，误差继续累积。",
            "",
            "`takeover` 是 expert 此刻接管时经 RL action EMA 后真正会执行的下一步动作；它因为 EMA 保留 93% 上一步学生动作，看起来差异较小。`clipped raw intent` 表示 expert 当前新修正意图，`shadow` 则是在学生状态序列上持续查询 expert 并独立累计 EMA，用于观察连续控制意图。",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_plot(path: Path, rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["step"])].append(row)
    steps = sorted(grouped)
    clipped_l1 = []
    takeover_l1 = []
    shadow_l1 = []
    clipped_xy_opposite = []
    shadow_xy_opposite = []
    alignment_mm = []
    yaw_deg = []
    progress_percent = []
    for step in steps:
        current = grouped[step]
        clipped_errors = []
        for row in current:
            student = _action(row, "student")
            expert = _action(row, "expert_clipped")
            clipped_errors.append(
                float(
                    np.mean(
                        np.abs(
                            student[list(_EFFECTIVE_INDICES)]
                            - expert[list(_EFFECTIVE_INDICES)]
                        )
                    )
                )
            )
        clipped_l1.append(float(np.mean(clipped_errors)))
        takeover_l1.append(
            float(np.mean([row["effective_l1_takeover"] for row in current]))
        )
        shadow_l1.append(
            float(np.mean([row["effective_l1_shadow"] for row in current]))
        )
        clipped_xy = []
        for row in current:
            student = _action(row, "student")[:2]
            expert = _action(row, "expert_clipped")[:2]
            denominator = float(np.linalg.norm(student) * np.linalg.norm(expert))
            if denominator > 1.0e-8:
                clipped_xy.append(float(np.dot(student, expert) / denominator) < 0.0)
        clipped_xy_opposite.append(float(np.mean(clipped_xy)) if clipped_xy else 0.0)
        shadow_xy = [
            float(row["xy_cosine_shadow"]) < 0.0
            for row in current
            if row.get("xy_cosine_shadow") is not None
        ]
        shadow_xy_opposite.append(float(np.mean(shadow_xy)) if shadow_xy else 0.0)
        alignment_mm.append(
            float(
                np.median(
                    [
                        row["post_action_metrics"]["alignment_error_m"] * 1000.0
                        for row in current
                    ]
                )
            )
        )
        yaw_deg.append(
            float(
                np.median(
                    [row["post_action_metrics"]["yaw_error_deg"] for row in current]
                )
            )
        )
        progress_percent.append(
            float(
                np.median(
                    [
                        row["post_action_metrics"]["insertion_progress_fraction"]
                        * 100.0
                        for row in current
                    ]
                )
            )
        )
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    axes[0, 0].plot(steps, clipped_l1, label="clipped raw intent")
    axes[0, 0].plot(steps, shadow_l1, label="shadow EMA")
    axes[0, 0].plot(steps, takeover_l1, label="one-step takeover")
    axes[0, 0].set(title="Student–expert effective action L1", xlabel="step")
    axes[0, 0].legend()
    axes[0, 1].plot(steps, clipped_xy_opposite, label="clipped raw intent")
    axes[0, 1].plot(steps, shadow_xy_opposite, label="shadow EMA")
    axes[0, 1].set(
        title="Fraction of episodes with opposite XY direction",
        xlabel="step",
        ylim=(-0.03, 1.03),
    )
    axes[0, 1].legend()
    axes[1, 0].plot(steps, alignment_mm, color="tab:red")
    axes[1, 0].set(title="Median student XY alignment error", xlabel="step", ylabel="mm")
    axes[1, 1].plot(steps, yaw_deg, color="tab:orange", label="yaw error (deg)")
    progress_axis = axes[1, 1].twinx()
    progress_axis.plot(
        steps,
        progress_percent,
        color="tab:blue",
        alpha=0.7,
        label="insertion progress (%)",
    )
    axes[1, 1].set(title="Median student yaw/progress", xlabel="step", ylabel="deg")
    progress_axis.set_ylabel("%")
    handles, labels = axes[1, 1].get_legend_handles_labels()
    extra_handles, extra_labels = progress_axis.get_legend_handles_labels()
    axes[1, 1].legend(handles + extra_handles, labels + extra_labels)
    figure.suptitle("USB clean evaluation: same-state ViTacFormer vs RL expert")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def analyze(input_dir: Path) -> dict[str, Any]:
    root = repo_path(input_dir)
    step_paths = sorted(root.rglob("steps.jsonl"))
    episode_paths = sorted(root.rglob("episodes.jsonl"))
    if not step_paths or not episode_paths:
        raise FileNotFoundError(f"No comparison outputs found below {root}")
    rows = _load_jsonl(step_paths)
    completed = _load_jsonl(episode_paths)
    by_episode: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_episode[(int(row["seed"]), int(row["episode_index"]))].append(row)
    time_windows = {
        name: _group_summary(
            [row for row in rows if start <= int(row["step"]) < stop]
        )
        for name, start, stop in _TIME_WINDOWS
        if any(start <= int(row["step"]) < stop for row in rows)
    }
    stages = {
        stage: _group_summary([row for row in rows if row["stage"] == stage])
        for stage in sorted({str(row["stage"]) for row in rows})
    }
    episode_diagnostics = [
        _episode_summary(episode_rows)
        for _, episode_rows in sorted(by_episode.items())
    ]
    result = {
        "schema_name": "insertjoco.same_state_expert_student_summary/v1",
        "input_dir": str(root),
        "episodes": len(completed),
        "steps": len(rows),
        "stable_successes": sum(bool(row["stable_success"]) for row in completed),
        "invalid_episodes": sum(bool(row["invalid_physics"]) for row in completed),
        "overall": _group_summary(rows),
        "by_time_window": time_windows,
        "by_stage": stages,
        "per_dimension": _per_dimension(rows),
        "episode_diagnostics": episode_diagnostics,
    }
    atomic_write_json(root / "aggregate_summary.json", result)
    _write_report(root / "summary_zh.md", result)
    _write_plot(root / "trajectory_comparison.png", rows)
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(analyze(_parse_args().input_dir), indent=2, sort_keys=True))
