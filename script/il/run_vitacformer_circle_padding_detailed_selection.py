"""Run statistically stronger clean model selection for Circle padding-only runs."""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from benchmark.common import atomic_write_json, repo_path
from script.il.run_vitacformer_circle_padding_200k_selection import (
    RUNS,
    CleanTarget,
    CircleRun,
    _discover,
)
from script.il.run_vitacformer_insert_only_noise_matrix import (
    _package_checkpoint,
    evaluate,
    ranking_key,
)


OUTPUT_NAME = "detailed_clean_model_selection"
REPORT_ROOT = repo_path(
    "eval_result/vitacformer/circle_padding_200k_detailed_selection"
)
SCREEN_EPISODES = 20
SCREEN_WORKERS = 8
SCREEN_SEED_START = 640_000
REFINE_TOP_K = 3
REFINE_EPISODES = 50
REFINE_WORKERS = 12
REFINE_SEED_START = 650_000
FORMAL_EPISODES = 100
FORMAL_WORKERS = 16
FORMAL_SEED_START = 660_000
MAX_STEPS = 500
VIDEO_LIMIT = 8
QUERY_INTERVAL = 5
TEMPORAL_ENSEMBLE_DECAY = 0.01


def _training_metrics(run_dir: Path) -> dict[int, dict[str, Any]]:
    checkpoints = {step for step, _ in _discover(run_dir)}
    result: dict[int, dict[str, Any]] = {}
    for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        step = int(row["step"])
        if step in checkpoints:
            result[step] = row
    return result


def _episode_rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _wilson(successes: int, episodes: int) -> tuple[float, float]:
    if episodes <= 0:
        return (math.nan, math.nan)
    z = 1.959963984540054
    proportion = successes / episodes
    denominator = 1.0 + z * z / episodes
    center = (proportion + z * z / (2.0 * episodes)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / episodes
            + z * z / (4.0 * episodes * episodes)
        )
        / denominator
    )
    return center - margin, center + margin


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _formal_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    failure_labels: Counter[str] = Counter()
    for row in rows:
        if not row.get("stable_success"):
            failure_labels.update(str(value) for value in row.get("failure_labels", []))
    progress = [
        float((row.get("failure_boundary") or {})["max_insertion_progress_fraction"])
        for row in rows
        if (row.get("failure_boundary") or {}).get("max_insertion_progress_fraction")
        is not None
    ]
    alignment = [
        float((row.get("failure_boundary") or {})["alignment_error_at_deepest_m"])
        for row in rows
        if (row.get("failure_boundary") or {}).get("alignment_error_at_deepest_m")
        is not None
    ]
    forces = [float(row["max_wrist_force_n"]) for row in rows]
    returns = [float(row["return"]) for row in rows]
    return {
        "failure_label_counts": dict(sorted(failure_labels.items())),
        "mean_max_insertion_progress_fraction": _mean(progress),
        "mean_alignment_error_at_deepest_m": _mean(alignment),
        "mean_max_wrist_force_n": _mean(forces),
        "mean_return": _mean(returns),
    }


def _representative_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    used: set[int] = set()

    def take(predicate: Any, count: int) -> None:
        for row in rows:
            seed = int(row["seed"])
            if seed in used or not predicate(row):
                continue
            selected.append(row)
            used.add(seed)
            if sum(1 for item in selected if predicate(item)) >= count:
                return

    take(lambda row: bool(row.get("stable_success")), 2)
    take(lambda row: bool(row.get("invalid_physics")), 1)
    take(lambda row: "xy_not_aligned" in row.get("failure_labels", []), 2)
    take(lambda row: "depth_not_reached" in row.get("failure_labels", []), 2)
    for row in rows:
        if len(selected) >= VIDEO_LIMIT:
            break
        seed = int(row["seed"])
        if seed not in used:
            selected.append(row)
            used.add(seed)
    return selected[:VIDEO_LIMIT]


def _record_representative_videos(
    *,
    run: CircleRun,
    checkpoint: Path,
    checkpoint_step: int,
    target: CleanTarget,
    output: Path,
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    for index, row in enumerate(_representative_rows(rows)):
        seed = int(row["seed"])
        result = evaluate(
            checkpoint=checkpoint,
            checkpoint_step=checkpoint_step,
            eval_group=target,
            output=output / f"seed_{seed}",
            gpu_id=run.gpu_id,
            seed_start=seed,
            episodes=1,
            max_steps=MAX_STEPS,
            workers=1,
            base_port=run.base_port + 80 + index,
            video_policy="all",
            temporal_ensemble_decay=TEMPORAL_ENSEMBLE_DECAY,
            query_interval=QUERY_INTERVAL,
        )
        manifest.append(
            {
                "seed": seed,
                "formal_stable_success": bool(row.get("stable_success")),
                "formal_invalid_physics": bool(row.get("invalid_physics")),
                "formal_failure_labels": row.get("failure_labels", []),
                "replay": result,
                "output": str((output / f"seed_{seed}").resolve()),
            }
        )
    atomic_write_json(output / "video_manifest_selection.json", manifest)
    return manifest


def _run_selection(run: CircleRun) -> dict[str, Any]:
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
    output = run.run_dir / OUTPUT_NAME
    screen = [
        evaluate(
            checkpoint=checkpoint,
            checkpoint_step=step,
            eval_group=target,
            output=output / "screen_20ep" / f"step_{step:08d}",
            gpu_id=run.gpu_id,
            seed_start=SCREEN_SEED_START,
            episodes=SCREEN_EPISODES,
            max_steps=MAX_STEPS,
            workers=SCREEN_WORKERS,
            base_port=run.base_port,
            temporal_ensemble_decay=TEMPORAL_ENSEMBLE_DECAY,
            query_interval=QUERY_INTERVAL,
        )
        for step, checkpoint in packaged
    ]
    finalists = sorted(screen, key=ranking_key)[:REFINE_TOP_K]
    refine: list[dict[str, Any]] = []
    for candidate in finalists:
        step = int(candidate["checkpoint_step"])
        refine.append(
            evaluate(
                checkpoint=by_step[step],
                checkpoint_step=step,
                eval_group=target,
                output=output / "refine_50ep" / f"step_{step:08d}",
                gpu_id=run.gpu_id,
                seed_start=REFINE_SEED_START,
                episodes=REFINE_EPISODES,
                max_steps=MAX_STEPS,
                workers=REFINE_WORKERS,
                base_port=run.base_port + 20,
                temporal_ensemble_decay=TEMPORAL_ENSEMBLE_DECAY,
                query_interval=QUERY_INTERVAL,
            )
        )
    selected = min(refine, key=ranking_key)
    selected_step = int(selected["checkpoint_step"])
    checkpoint = by_step[selected_step]
    formal = evaluate(
        checkpoint=checkpoint,
        checkpoint_step=selected_step,
        eval_group=target,
        output=output / "formal_clean_100ep",
        gpu_id=run.gpu_id,
        seed_start=FORMAL_SEED_START,
        episodes=FORMAL_EPISODES,
        max_steps=MAX_STEPS,
        workers=FORMAL_WORKERS,
        base_port=run.base_port + 40,
        temporal_ensemble_decay=TEMPORAL_ENSEMBLE_DECAY,
        query_interval=QUERY_INTERVAL,
    )
    rows = _episode_rows(output / "formal_clean_100ep" / "episodes.jsonl")
    videos = _record_representative_videos(
        run=run,
        checkpoint=checkpoint,
        checkpoint_step=selected_step,
        target=target,
        output=output / "representative_videos",
        rows=rows,
    )
    result = {
        "key": run.key,
        "label": run.label,
        "eval_profile": run.eval_profile_name,
        "protocol": {
            "screen_episodes_per_checkpoint": SCREEN_EPISODES,
            "screen_seed_start": SCREEN_SEED_START,
            "refine_top_k": REFINE_TOP_K,
            "refine_episodes_per_checkpoint": REFINE_EPISODES,
            "refine_seed_start": REFINE_SEED_START,
            "formal_episodes": FORMAL_EPISODES,
            "formal_seed_start": FORMAL_SEED_START,
            "query_interval": QUERY_INTERVAL,
            "temporal_ensemble_decay": TEMPORAL_ENSEMBLE_DECAY,
        },
        "training_metrics": _training_metrics(run.run_dir),
        "screen": screen,
        "refine": refine,
        "selected_checkpoint_step": selected_step,
        "selected_checkpoint": str(checkpoint.resolve()),
        "formal_clean_evaluation": formal,
        "formal_diagnostics": _formal_diagnostics(rows),
        "representative_videos": videos,
    }
    atomic_write_json(output / "selection.json", result)
    return result


def _percent(value: Any) -> str:
    return f"{float(value):.1%}"


def _metric(value: Any, digits: int = 4) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


def _write_report(results: list[dict[str, Any]]) -> None:
    lines = [
        "# Circle padding-only ViTacFormer详细model selection",
        "",
        "两组实验均在对应资产的无观测噪声环境评测，动作执行固定为"
        "`query_interval=5`、`temporal_ensemble_decay=0.01`。",
        "每个checkpoint首先使用同一组20个seeds筛选，前三名使用另一组50个"
        "seeds复评，最终checkpoint再使用独立100个seeds正式评测。",
        "",
    ]
    for result in results:
        lines.extend([f"## {result['label']}", "", "### 20-episode全checkpoint筛选", ""])
        lines.extend(
            [
                "| step | train action L1 | train tactile L1 | stable | ever | strict | invalid | action越界episode | 平均成功步 |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        training = {int(key): value for key, value in result["training_metrics"].items()}
        for row in sorted(result["screen"], key=lambda value: int(value["checkpoint_step"])):
            step = int(row["checkpoint_step"])
            train = training.get(step, {})
            lines.append(
                f"| {step:,} | {_metric(train.get('action_l1'), 5)} | "
                f"{_metric(train.get('tactile_l1'), 5)} | "
                f"{_percent(row['stable_success_rate'])} | "
                f"{_percent(row['ever_success_rate'])} | "
                f"{_percent(row['stable_strict_success_rate'])} | "
                f"{_percent(row['invalid_physics_rate'])} | "
                f"{_percent(row['action_out_of_range_episode_rate'])} | "
                f"{_metric(row['successful_mean_steps_to_stable_success'], 1)} |"
            )
        lines.extend(["", "### Top-3 50-episode复评", ""])
        lines.extend(
            [
                "| step | stable | ever | strict | invalid | action越界episode | 平均成功步 |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in sorted(result["refine"], key=ranking_key):
            lines.append(
                f"| {int(row['checkpoint_step']):,} | "
                f"{_percent(row['stable_success_rate'])} | "
                f"{_percent(row['ever_success_rate'])} | "
                f"{_percent(row['stable_strict_success_rate'])} | "
                f"{_percent(row['invalid_physics_rate'])} | "
                f"{_percent(row['action_out_of_range_episode_rate'])} | "
                f"{_metric(row['successful_mean_steps_to_stable_success'], 1)} |"
            )
        formal = result["formal_clean_evaluation"]
        low, high = _wilson(int(formal["stable_success_count"]), int(formal["episodes"]))
        diagnostics = result["formal_diagnostics"]
        lines.extend(
            [
                "",
                "### 独立100-episode最终结果",
                "",
                f"- 选中checkpoint：`{result['selected_checkpoint_step']:,}`",
                f"- Stable success：{int(formal['stable_success_count'])}/100（{_percent(formal['stable_success_rate'])}），Wilson 95% CI `{low:.1%}–{high:.1%}`",
                f"- Ever success：{_percent(formal['ever_success_rate'])}",
                f"- Stable strict success：{_percent(formal['stable_strict_success_rate'])}",
                f"- Invalid physics：{_percent(formal['invalid_physics_rate'])}",
                f"- Action越界episode：{_percent(formal['action_out_of_range_episode_rate'])}",
                f"- Action越界step：{_percent(formal['action_out_of_range_step_rate'])}",
                f"- 成功episode平均达到稳定成功的步数：{_metric(formal['successful_mean_steps_to_stable_success'], 1)}",
                f"- 失败标签计数：`{diagnostics['failure_label_counts']}`",
                f"- 平均最深处XY误差：{_metric((diagnostics['mean_alignment_error_at_deepest_m'] or 0.0) * 1000.0, 3)} mm",
                f"- 平均最大插入比例：{_metric(diagnostics['mean_max_insertion_progress_fraction'], 4)}",
                f"- 平均最大腕部力：{_metric(diagnostics['mean_max_wrist_force_n'], 2)} N",
                f"- 代表性视频目录：`{result['representative_videos'][0]['output'] if result['representative_videos'] else 'none'}` 的上级目录",
                "",
            ]
        )
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    (REPORT_ROOT / "summary_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    with ThreadPoolExecutor(max_workers=len(RUNS)) as executor:
        results = list(executor.map(_run_selection, RUNS))
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(REPORT_ROOT / "summary.json", {"groups": results})
    _write_report(results)
    print(f"[circle-padding-detailed-selection] complete: {REPORT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
