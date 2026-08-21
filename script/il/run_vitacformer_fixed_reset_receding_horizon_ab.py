"""Compare temporal ensemble with true receding-horizon execution."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from benchmark.common import atomic_write_json, repo_path
from script.il.run_vitacformer_fixed_reset_selection import (
    EXPERIMENTS,
    Experiment,
    _evaluate_with_retries,
)

BASELINE_REPORT = repo_path(
    "eval_result/vitacformer/fixed_peg_socket_v1_tip28_yaw30_selection/summary.json"
)
OUTPUT = repo_path(
    "eval_result/vitacformer/fixed_peg_socket_receding_horizon_ab"
)
TARGET_KEYS = ("usb_padding_only", "circle_padding_only")


def _load_jsonl(path: Path) -> dict[int, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {int(record["seed"]): record for record in records}


def _paired_counts(
    baseline_path: Path,
    receding_path: Path,
) -> dict[str, int]:
    baseline = _load_jsonl(baseline_path)
    receding = _load_jsonl(receding_path)
    if baseline.keys() != receding.keys():
        raise ValueError("Baseline and receding-horizon seeds do not match")
    baseline_only = 0
    receding_only = 0
    both = 0
    neither = 0
    for seed in baseline:
        old = bool(baseline[seed]["stable_success"])
        new = bool(receding[seed]["stable_success"])
        if old and new:
            both += 1
        elif old:
            baseline_only += 1
        elif new:
            receding_only += 1
        else:
            neither += 1
    return {
        "both_success": both,
        "baseline_only_success": baseline_only,
        "receding_horizon_only_success": receding_only,
        "neither_success": neither,
    }


def _evaluate_one(
    experiment: Experiment,
    baseline: dict[str, Any],
) -> dict[str, Any]:
    formal = dict(baseline["formal_evaluation"])
    checkpoint = Path(str(baseline["selected_checkpoint"]))
    model_selection = checkpoint.parent.parent
    output = model_selection / "formal_100ep_receding_horizon"
    receding = _evaluate_with_retries(
        checkpoint=checkpoint,
        checkpoint_step=int(baseline["selected_checkpoint_step"]),
        eval_group=experiment.eval_target,
        output=output,
        gpu_id=experiment.gpu_id,
        seed_start=int(formal["seed_start"]),
        episodes=int(formal["episodes"]),
        max_steps=int(formal["max_steps"]),
        workers=int(formal["workers"]),
        base_port=experiment.base_port + 1_000,
        execution_strategy="receding_horizon",
    )
    paired = _paired_counts(
        model_selection / "formal_100ep/episodes.jsonl",
        output / "episodes.jsonl",
    )
    return {
        "key": experiment.key,
        "label": experiment.label,
        "selected_checkpoint_step": int(baseline["selected_checkpoint_step"]),
        "selected_checkpoint": str(checkpoint.resolve()),
        "baseline_temporal_ensemble": formal,
        "receding_horizon": receding,
        "paired_stable_success": paired,
    }


def _write_report(results: list[dict[str, Any]]) -> None:
    lines = [
        "# ViTacFormer Temporal Ensemble / 无Ensemble对照",
        "",
        (
            "使用相同padding-only最佳checkpoint、相同评测环境和相同100个seed。"
            "基线为query interval 5、decay 0.01；无Ensemble组每个控制步重新预测，"
            "仅执行最新chunk的第0步。"
        ),
        "",
        (
            "| 资产 | checkpoint | 基线Stable | 无Ensemble Stable | "
            "基线Ever | 无Ensemble Ever | 基线Invalid | 无Ensemble Invalid | "
            "基线独有成功 | 无Ensemble独有成功 |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        baseline = result["baseline_temporal_ensemble"]
        receding = result["receding_horizon"]
        paired = result["paired_stable_success"]
        lines.append(
            f"| {result['label']} | {result['selected_checkpoint_step']:,} | "
            f"{float(baseline['stable_success_rate']):.1%} | "
            f"{float(receding['stable_success_rate']):.1%} | "
            f"{float(baseline['ever_success_rate']):.1%} | "
            f"{float(receding['ever_success_rate']):.1%} | "
            f"{float(baseline['invalid_physics_rate']):.1%} | "
            f"{float(receding['invalid_physics_rate']):.1%} | "
            f"{paired['baseline_only_success']} | "
            f"{paired['receding_horizon_only_success']} |"
        )
    (OUTPUT / "summary_zh.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    baseline_payload = json.loads(BASELINE_REPORT.read_text(encoding="utf-8"))
    by_key = {
        str(result["key"]): result
        for result in baseline_payload["experiments"]
    }
    experiments = {
        experiment.key: experiment
        for experiment in EXPERIMENTS
        if experiment.key in TARGET_KEYS
    }
    missing = (set(TARGET_KEYS) - by_key.keys()) | (
        set(TARGET_KEYS) - experiments.keys()
    )
    if missing:
        raise ValueError(f"Missing A/B definitions: {sorted(missing)}")

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(_evaluate_one, experiments[key], by_key[key])
            for key in TARGET_KEYS
        ]
        results = [future.result() for future in futures]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(OUTPUT / "summary.json", {"experiments": results})
    _write_report(results)
    print(f"[receding-horizon-ab] complete: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
