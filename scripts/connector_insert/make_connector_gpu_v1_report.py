from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt


ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
ITERATION_RE = re.compile(r"iteration\s+(\d+)/(\d+)\s+\|\s+steps\s+([0-9.]+)([KM]?)/")
SUCCESS_RE = re.compile(r"\[TASK\].*SUCCESS\s+([0-9.]+)%")
RETURN_RE = re.compile(r"raw return\s+([0-9.]+)")
PHYSICS_RE = re.compile(
    r"invalid\s+(\d+)\s+\|\s+emergency\s+(\d+)\s+\|\s+peer truncations\s+(\d+)"
)

RUNS = {
    "USB-A": "usb_a_current_reward_v1",
    "Type-C": "type_c_current_reward_v1",
}


def parse_steps(value: str, suffix: str) -> int:
    multiplier = {"": 1, "K": 1_000, "M": 1_000_000}[suffix]
    return int(round(float(value) * multiplier))


def parse_rollout_log(
    path: Path,
) -> tuple[list[dict[str, float | int]], dict[str, int]]:
    rows: list[dict[str, float | int]] = []
    current: dict[str, float | int] | None = None
    physics = {"invalid": 0, "emergency": 0, "peer_truncations": 0}
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = ANSI_RE.sub("", raw_line)
        iteration_match = ITERATION_RE.search(line)
        if iteration_match:
            current = {
                "iteration": int(iteration_match.group(1)),
                "step": parse_steps(iteration_match.group(3), iteration_match.group(4)),
            }
            continue
        if current is not None:
            success_match = SUCCESS_RE.search(line)
            if success_match:
                current["success_rate"] = float(success_match.group(1)) / 100.0
                return_match = RETURN_RE.search(line)
                current["mean_episode_return"] = (
                    float(return_match.group(1)) if return_match else float("nan")
                )
                rows.append(current)
                current = None
        physics_match = PHYSICS_RE.search(line)
        if physics_match:
            physics["invalid"] += int(physics_match.group(1))
            physics["emergency"] += int(physics_match.group(2))
            physics["peer_truncations"] += int(physics_match.group(3))
    return rows, physics


def eval_rows(run_dir: Path, label: str) -> list[dict[str, object]]:
    rows = []
    for path in sorted((run_dir / "gpu_eval").glob("iteration_*/summary.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "asset": label,
                "step": int(value["checkpoint_timesteps"]),
                "legacy_success_rate": float(value["success_rate"]),
                "strict_success_rate": float(value["strict_connector_success_rate"]),
                "mean_root_xy_mm": float(value["mean_final_root_xy_m"]) * 1000.0,
                "mean_root_z_mm": float(value["mean_final_root_z_m"]) * 1000.0,
                "mean_yaw_error_deg": float(value["mean_final_yaw_error_deg"]),
                "engage_half_rate": float(value["reward_engage_half_mean"]),
                "engage_rate": float(value["reward_engage_mean"]),
                "mean_return": float(value["mean_episode_return"]),
                "invalid_episodes": int(value["invalid_physics_episodes"]),
                "not_fully_inserted": int(
                    value["failure_reason_counts"].get("not_fully_inserted", 0)
                ),
                "xy_not_aligned": int(
                    value["failure_reason_counts"].get("xy_not_aligned", 0)
                ),
                "insertion_depth_mm": float(value["insertion_depth_m"]) * 1000.0,
                "engage_threshold_mm": float(value["engage_root_z_threshold_m"])
                * 1000.0,
                "success_threshold_mm": float(value["success_root_z_threshold_m"])
                * 1000.0,
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_rollouts(
    root: Path, rollouts: dict[str, list[dict[str, float | int]]]
) -> None:
    visuals = root / "visuals"
    visuals.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 6.5), sharex=True)
    for label, rows in rollouts.items():
        steps = [float(row["step"]) / 1e6 for row in rows]
        axes[0].plot(
            steps, [100.0 * float(row["success_rate"]) for row in rows], label=label
        )
        axes[1].plot(
            steps, [float(row["mean_episode_return"]) for row in rows], label=label
        )
    axes[0].set_ylabel("Rollout success (%)")
    axes[0].set_ylim(-1.5, 101.5)
    axes[1].set_ylabel("Mean episode return")
    axes[1].set_xlabel("Environment steps (million)")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.suptitle("Connector current-reward V1 training")
    fig.tight_layout()
    fig.savefig(visuals / "rollout_success_comparison.png", dpi=180)
    plt.close(fig)


def plot_evals(root: Path, rows: list[dict[str, object]]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.0), sharex=True)
    for label in RUNS:
        selected = [row for row in rows if row["asset"] == label]
        steps = [float(row["step"]) / 1e6 for row in selected]
        axes[0, 0].plot(
            steps,
            [100.0 * float(row["legacy_success_rate"]) for row in selected],
            marker="o",
            label=label,
        )
        axes[0, 1].plot(
            steps,
            [float(row["mean_root_xy_mm"]) for row in selected],
            marker="o",
            label=label,
        )
        axes[1, 0].plot(
            steps,
            [float(row["mean_root_z_mm"]) for row in selected],
            marker="o",
            label=label,
        )
        axes[1, 1].plot(
            steps,
            [float(row["mean_yaw_error_deg"]) for row in selected],
            marker="o",
            label=label,
        )
        axes[1, 0].axhline(
            float(selected[-1]["insertion_depth_mm"]), linestyle="--", alpha=0.5
        )
    axes[0, 0].set_ylabel("Eval success (%)")
    axes[0, 0].set_ylim(-1.5, 101.5)
    axes[0, 1].set_ylabel("Final root XY (mm)")
    axes[1, 0].set_ylabel("Final root Z (mm)")
    axes[1, 1].set_ylabel("Final yaw error (deg)")
    for axis in axes.flat:
        axis.set_xlabel("Environment steps (million)")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.suptitle("Connector V1 deterministic GPU evaluation (256 episodes)")
    fig.tight_layout()
    fig.savefig(root / "visuals" / "gpu_eval_progress.png", dpi=180)
    plt.close(fig)


def write_summary(
    root: Path, evals: list[dict[str, object]], physics: dict[str, dict[str, int]]
) -> None:
    final = {
        label: [row for row in evals if row["asset"] == label][-1] for label in RUNS
    }
    lines = [
        "# Connector GPU current-reward V1 5M 结果",
        "",
        "两条训练均正常结束（exit code 0），每个资产使用独立纯 PPO policy、单卡 256 environments、seed 0，实际训练 5,013,504 transitions。",
        "",
        "| Asset | rollout final | deterministic eval | strict eval | final root XY | final root Z | entry Z | yaw error | 主要失败 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for label, row in final.items():
        lines.append(
            f"| {label} | 0% | {100 * float(row['legacy_success_rate']):.1f}% | "
            f"{100 * float(row['strict_success_rate']):.1f}% | {float(row['mean_root_xy_mm']):.3f} mm | "
            f"{float(row['mean_root_z_mm']):.3f} mm | {float(row['insertion_depth_mm']):.1f} mm | "
            f"{float(row['mean_yaw_error_deg']):.2f} deg | not_fully_inserted "
            f"{int(row['not_fully_inserted'])}/256 |"
        )
    lines += [
        "",
        "## 结论",
        "",
        "V1 并非完全没有学习：两种策略都学会了较稳定的 XY 对准和下降，但停在孔口附近，没有跨过 engagement milestone。USB-A 最终平均 root Z 为 18.207 mm，而孔口为 18.0 mm；Type-C 为 10.647 mm，而孔口为 9.3 mm。两者五次 256-episode eval 的 legacy/strict success 均为 0。",
        "",
        "最终 yaw error 仍约 24--27 度，说明当前不含姿态项的 reward 没有学出 connector 方向对齐。penetration 和腕力均较小，失败不像穿墙或暴力接触，更接近在孔口上方稳定悬停。",
        "",
        "因此当前 reward V1 不适合直接扩展到 20M。下一步应做固定 5M 预算的 reward V2 对照，增加 symmetry-aware yaw 引导和以 tip/entry 为基准的连续插入进度，但保持资产、PPO、seed、环境数和评测协议不变。",
        "",
        "训练期 USB-A/Type-C 分别出现 5/49 个真实 qacc_limit invalid world；Type-C 的 49 个事件触发 39 次同步 emergency reset 和 9,935 个健康 peer truncation。五次正式 eval 中仅 USB-A 4M checkpoint 出现 1/256 invalid，两个 final eval 均为 0 invalid。V2 应继续记录这一现象，但先不把同步 peer truncation 当成独立物理失败，也不在 reward 对照前改 physics contract。",
        "",
        "## 训练物理事件",
        "",
        "| Asset | actual invalid | emergency reset | peer truncations |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label in RUNS:
        value = physics[label]
        lines.append(
            f"| {label} | {value['invalid']} | {value['emergency']} | {value['peer_truncations']} |"
        )
    lines += [
        "",
        "## 可视化与数据",
        "",
        "- `visuals/rollout_success_comparison.png`：训练 rollout success 与 episode return。success 全程为 0，图仍保留作为正式阴性结果。",
        "- `visuals/gpu_eval_progress.png`：五个 checkpoint 的 success、root XY/Z 和 yaw。Z 图中的虚线是各资产孔口高度。",
        "- `gpu_eval_progress.csv`：五次、每次 256 episodes 的评测原始汇总。",
        "- 每个 run 下的 `rollout_success.csv` 和 `rollout_success.png`：单资产训练曲线。",
    ]
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    rollouts: dict[str, list[dict[str, float | int]]] = {}
    physics: dict[str, dict[str, int]] = {}
    evals: list[dict[str, object]] = []
    for label, run_name in RUNS.items():
        run_dir = root / "runs" / run_name / "run"
        rows, event_counts = parse_rollout_log(
            root / f"{'usb_a' if label == 'USB-A' else 'type_c'}_train.log"
        )
        rollouts[label] = rows
        physics[label] = event_counts
        write_csv(
            run_dir / "rollout_success.csv",
            [
                {
                    "step": row["step"],
                    "success_rate": row["success_rate"],
                    "mean_episode_return": row["mean_episode_return"],
                }
                for row in rows
            ],
        )
        fig, axis = plt.subplots(figsize=(7.0, 3.8))
        axis.plot(
            [float(row["step"]) / 1e6 for row in rows],
            [100.0 * float(row["success_rate"]) for row in rows],
        )
        axis.set(
            xlabel="Environment steps (million)",
            ylabel="Rollout success (%)",
            ylim=(-1.5, 101.5),
            title=f"{label} rollout success",
        )
        axis.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(run_dir / "rollout_success.png", dpi=180)
        plt.close(fig)
        evals.extend(eval_rows(run_dir, label))
    write_csv(root / "gpu_eval_progress.csv", evals)
    plot_rollouts(root, rollouts)
    plot_evals(root, evals)
    write_summary(root, evals, physics)


if __name__ == "__main__":
    main()
