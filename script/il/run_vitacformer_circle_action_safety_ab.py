"""Evaluate Circle checkpoints with only RL action clamp/workspace bounds restored."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from benchmark.common import atomic_write_json, repo_path
from script.il.run_vitacformer_circle_padding_200k_selection import (
    RUNS,
    CleanTarget,
)
from script.il.run_vitacformer_insert_only_noise_matrix import evaluate

REPORT_ROOT = repo_path("eval_result/vitacformer/circle_action_safety_ab")
FORMAL_SEED_START = 660_000


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _episode_rows(path: Path) -> dict[int, dict[str, Any]]:
    return {
        int(row["seed"]): row
        for row in (
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }


def _paired(a_path: Path, b_path: Path) -> dict[str, int]:
    arm_a = _episode_rows(a_path)
    arm_b = _episode_rows(b_path)
    if arm_a.keys() != arm_b.keys():
        raise ValueError("A/B seed sets do not match")
    counts = {
        "both_success": 0,
        "a_only_success": 0,
        "b_only_success": 0,
        "neither_success": 0,
        "a_invalid_b_valid": 0,
        "b_invalid_a_valid": 0,
    }
    for seed, a_row in arm_a.items():
        b_row = arm_b[seed]
        a_success = bool(a_row["stable_success"])
        b_success = bool(b_row["stable_success"])
        if a_success and b_success:
            counts["both_success"] += 1
        elif a_success:
            counts["a_only_success"] += 1
        elif b_success:
            counts["b_only_success"] += 1
        else:
            counts["neither_success"] += 1
        a_invalid = bool(a_row["invalid_physics"])
        b_invalid = bool(b_row["invalid_physics"])
        counts["a_invalid_b_valid"] += int(a_invalid and not b_invalid)
        counts["b_invalid_a_valid"] += int(b_invalid and not a_invalid)
    return counts


def _run_one(index: int, args: argparse.Namespace) -> dict[str, Any]:
    run = RUNS[index]
    selection_root = run.run_dir / "detailed_clean_model_selection"
    selection = _read_json(selection_root / "selection.json")
    checkpoint = Path(selection["selected_checkpoint"]).resolve()
    checkpoint_step = int(selection["selected_checkpoint_step"])
    target = CleanTarget(
        key="clean",
        profile=run.eval_profile_name,
        eval_profile=run.eval_profile,
    )
    arm_b_root = selection_root / "formal_clean_100ep_rl_clamp_workspace"
    arm_b = evaluate(
        checkpoint=checkpoint,
        checkpoint_step=checkpoint_step,
        eval_group=target,
        output=arm_b_root,
        gpu_id=run.gpu_id,
        seed_start=FORMAL_SEED_START,
        episodes=args.episodes,
        max_steps=args.max_steps,
        workers=args.workers,
        base_port=run.base_port + 200,
        temporal_ensemble_decay=0.01,
        query_interval=5,
        imitation_action_mode="rl_clamp_workspace",
    )
    arm_a_root = selection_root / "formal_clean_100ep"
    return {
        "key": run.key,
        "label": run.label,
        "checkpoint": str(checkpoint),
        "checkpoint_step": checkpoint_step,
        "seed_start": FORMAL_SEED_START,
        "episodes": args.episodes,
        "arm_a_direct": selection["formal_clean_evaluation"],
        "arm_b_rl_clamp_workspace": arm_b,
        "paired": _paired(
            arm_a_root / "episodes.jsonl",
            arm_b_root / "episodes.jsonl",
        ),
        "arm_a_output": str(arm_a_root.resolve()),
        "arm_b_output": str(arm_b_root.resolve()),
    }


def _write_report(rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Circle ViTacFormer action safety A/B",
        "",
        (
            "A/B使用同一checkpoint、660000–660099 seeds、clean环境、500步上限、"
            "query_interval=5和temporal ensemble decay=0.01。"
        ),
        "",
        "- A：直接执行数据契约中的EMA后applied action。",
        "- B：不增加第二层EMA；只增加[-1,1] clamp和socket-relative workspace bound。",
        "",
        "| 资产 | checkpoint | A stable | B stable | A invalid | B invalid | A独有 | B独有 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        arm_a = row["arm_a_direct"]
        arm_b = row["arm_b_rl_clamp_workspace"]
        paired = row["paired"]
        lines.append(
            f"| {row['label']} | {row['checkpoint_step']:,} | "
            f"{float(arm_a['stable_success_rate']):.1%} | "
            f"{float(arm_b['stable_success_rate']):.1%} | "
            f"{float(arm_a['invalid_physics_rate']):.1%} | "
            f"{float(arm_b['invalid_physics_rate']):.1%} | "
            f"{paired['a_only_success']} | {paired['b_only_success']} |"
        )
    (REPORT_ROOT / "summary_zh.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if min(args.episodes, args.max_steps, args.workers) <= 0:
        raise SystemExit("episodes, max_steps and workers must be positive")
    if args.episodes != 100:
        raise SystemExit("This paired A/B requires the existing 100-seed A arm")
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(RUNS)) as executor:
        rows = list(executor.map(lambda index: _run_one(index, args), range(len(RUNS))))
    atomic_write_json(REPORT_ROOT / "summary.json", {"groups": rows})
    _write_report(rows)
    print(f"[circle-action-safety-ab] complete: {REPORT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
