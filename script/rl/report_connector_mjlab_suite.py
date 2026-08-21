from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from script.rl.analyze_connector_mjlab_suite import (
    COMBINED_PLOT_PATH,
    LOG_ROOT,
    PROFILE_ASSETS,
    STATUS_PATH,
)
from script.rl.report_regular_shape_mjlab_suite import parse_physics_reasons
from script.rl.verify_connector_mjlab_suite import CUTOFF_MILESTONE_ITERATIONS
from script.rl.verify_connector_mjlab_suite import REPORT_PATH as VERIFICATION_PATH
from script.rl.verify_regular_shape_mjlab_suite import ROOT

LABELS = {
    "usb_a_episode_noise_2mm_30m": "USB-A",
    "type_c_episode_noise_2mm_30m": "Type-C",
}
MILESTONE_LABELS = ("5M", "10M", "15M", "20M")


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


def _percent(value: float) -> str:
    return f"{100.0 * float(value):.2f}%"


def build_report() -> str:
    verification = _load_json(VERIFICATION_PATH)
    if verification.get("status") != "verified":
        raise RuntimeError(f"Suite is not verified: {VERIFICATION_PATH}")
    if verification.get("postprocessing_scope") != "rollout_success_curves_only":
        raise RuntimeError("Unexpected connector postprocessing scope")
    status = _load_json(STATUS_PATH)
    records = []
    for profile in PROFILE_ASSETS:
        run = _only_run(profile)
        launch_log = Path(status["profiles"][profile]["launch_log"])
        records.append(
            {
                "profile": profile,
                "label": LABELS[profile],
                "run": run,
                "status": status["profiles"][profile],
                "physics": parse_physics_reasons(
                    launch_log.read_text(encoding="utf-8", errors="replace")
                ),
                "epa_warnings": launch_log.read_text(
                    encoding="utf-8", errors="replace"
                ).count("EPA horizon"),
            }
        )

    lines = [
        "# Connector MJLab 2 mm Episode Noise 约25M截止实验总结",
        "",
        f"更新时间：{datetime.now(tz=UTC).date().isoformat()}",
        "",
        "## 1. 实验范围与状态",
        "",
        "USB-A 和 Type-C 使用现有 0.5 mm clearance 资产。Socket position观测噪声",
        "为XYZ每轴2 mm episode bias、0 mm step noise；relative-yaw观测保持5°",
        "episode bias。训练原计划30M，后按用户要求在约25M停止，不再续训。",
        "USB-A日志停止于25,133,056 steps，Type-C停止于24,870,912 steps；",
        "两者最后完整checkpoint均为 `model_744.pt`（24,412,160 steps）。",
        "",
        "本次停止后的后处理范围仅为 rollout success 曲线；**未执行 model selection，",
        "也未生成所谓最佳checkpoint视频**。训练时已经完成的5M/10M/15M/20M",
        "评测和5-episode视频予以保留。",
        "",
        "综合曲线：" + _doc_link(COMBINED_PLOT_PATH, COMBINED_PLOT_PATH.name) + "。",
        "",
        "| 资产 | 最后日志steps | 最后checkpoint | 单资产CSV | 单资产曲线 |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for row in records:
        run = row["run"]
        item = row["status"]
        lines.append(
            f"| {row['label']} | {int(item['last_logged_timesteps']):,} | "
            f"`{item['last_checkpoint']}` | "
            f"{_doc_link(run / 'rollout_success.csv', 'CSV')} | "
            f"{_doc_link(run / 'rollout_success.png', 'PNG')} |"
        )

    lines.extend(
        [
            "",
            "## 2. 训练中正式评测与视频",
            "",
            "数值为 `strict success / loose success / invalid`，每次256 episodes。",
            "视频为训练过程中独立生成的5个连续episode，提前结束不补帧。",
            "",
            "| Steps | " + " | ".join(row["label"] for row in records) + " |",
            "| ---: | " + " | ".join("---:" for _ in records) + " |",
        ]
    )
    for label, iteration in zip(
        MILESTONE_LABELS, CUTOFF_MILESTONE_ITERATIONS, strict=True
    ):
        values = []
        for row in records:
            summary = _load_json(
                row["run"] / "gpu_eval" / f"iteration_{iteration:05d}" / "summary.json"
            )
            values.append(
                f"{_percent(summary['strict_success_rate'])} / "
                f"{_percent(summary['success_rate'])} / "
                f"{_percent(summary['invalid_physics_rate'])}"
            )
        lines.append(f"| {label} | " + " | ".join(values) + " |")

    lines.extend(["", "训练中视频：", ""])
    for row in records:
        links = []
        for label, iteration in zip(
            MILESTONE_LABELS, CUTOFF_MILESTONE_ITERATIONS, strict=True
        ):
            directory = row["run"] / "gpu_videos" / f"iteration_{iteration:05d}"
            links.append(
                f"{label} "
                f"({_doc_link(directory / 'trained_front.mp4', 'front')}, "
                f"{_doc_link(directory / 'trained_wrist.mp4', 'wrist')})"
            )
        lines.append(f"- {row['label']}：" + "；".join(links))

    totals: Counter[str] = Counter()
    for row in records:
        totals.update(row["physics"])
    lines.extend(
        [
            "",
            "## 3. 训练期 invalid physics",
            "",
            "| 资产 | qacc limit | Peg tilt | Grasp separation | Invalid合计 | EPA warnings |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in records:
        reasons = row["physics"]
        lines.append(
            f"| {row['label']} | {reasons['qacc_limit']} | {reasons['peg_tilt']} | "
            f"{reasons['grasp_separation']} | {sum(reasons.values())} | "
            f"{row['epa_warnings']} |"
        )
    lines.append(
        f"| 合计 | {totals['qacc_limit']} | {totals['peg_tilt']} | "
        f"{totals['grasp_separation']} | {sum(totals.values())} | "
        f"{sum(int(row['epa_warnings']) for row in records)} |"
    )

    lines.extend(
        [
            "",
            "## 4. Reward 与观测",
            "",
            "两个资产使用 `factory_v1` / `tacinsert` connector reward：XY/Z distance、",
            "action与action-gradient penalty、插入milestone、30 N wrist-force penalty，",
            "以及基于symmetry phase error的orientation reward和phase gating。Actor使用",
            "27维观测，包含相对socket position、phase sin/cos、wrench、速度与previous",
            "action；Critic使用71维privileged state。MuJoCo EPA horizon为64。",
            "",
            "## 5. 结论",
            "",
            "USB-A和Type-C已按用户要求停在约25M。Rollout success曲线、训练中评测",
            "和训练中视频均已核验；停止后未做model selection。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the connector result report.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or (
        ROOT / "docs" / "connector_mjlab_episode_noise_2mm_stopped_at_25m_results.md"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_report(), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
