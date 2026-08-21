"""Run the missing ViTacFormer action-execution arm on fixed checkpoints/seeds."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from benchmark.common import atomic_write_json, repo_path
from script.il.run_vitacformer_clean_asset_comparison import (
    GROUPS,
    CleanEvaluationTarget,
)
from script.il.run_vitacformer_insert_only_noise_matrix import evaluate

A_REPORT = Path(
    "eval_result/vitacformer/clean_asset_comparison_alltrain_v4/summary.json"
)
DEFAULT_REPORT_ROOT = Path(
    "eval_result/vitacformer/action_execution_ab_alltrain_v4"
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _paired_counts(a_path: Path, b_path: Path) -> dict[str, int]:
    def load(path: Path) -> dict[int, dict[str, Any]]:
        return {
            int(row["seed"]): row
            for row in (
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        }

    arm_a = load(a_path)
    arm_b = load(b_path)
    if arm_a.keys() != arm_b.keys():
        raise ValueError("A/B episode seeds do not match")
    result = {
        "both_success": 0,
        "a_only_success": 0,
        "b_only_success": 0,
        "neither_success": 0,
        "a_invalid_b_not_invalid": 0,
        "b_invalid_a_not_invalid": 0,
    }
    for seed in arm_a:
        a_success = bool(arm_a[seed]["stable_success"])
        b_success = bool(arm_b[seed]["stable_success"])
        if a_success and b_success:
            result["both_success"] += 1
        elif a_success:
            result["a_only_success"] += 1
        elif b_success:
            result["b_only_success"] += 1
        else:
            result["neither_success"] += 1
        a_invalid = bool(arm_a[seed]["invalid_physics"])
        b_invalid = bool(arm_b[seed]["invalid_physics"])
        result["a_invalid_b_not_invalid"] += int(a_invalid and not b_invalid)
        result["b_invalid_a_not_invalid"] += int(b_invalid and not a_invalid)
    return result


def _write_report(rows: list[dict[str, Any]], output: Path) -> None:
    lines = [
        "# ViTacFormer动作执行A/B",
        "",
        "两组使用相同checkpoint、环境、430000–430099 seeds、500步上限和稳定成功判定。",
        "",
        "- A：query_interval=5，decay=0.01（已有正式评测）",
        "- B：query_interval=1，decay=0.25（本次补测）",
        "",
        "| 资产 | checkpoint | A成功 | B成功 | A invalid | B invalid | A独有成功 | B独有成功 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        a = row["arm_a"]
        b = row["arm_b"]
        paired = row["paired"]
        lines.append(
            "| {label} | {step} | {a_success:.1%} | {b_success:.1%} | "
            "{a_invalid:.1%} | {b_invalid:.1%} | {a_only} | {b_only} |".format(
                label=row["label"],
                step=row["checkpoint_step"],
                a_success=float(a["stable_success_rate"]),
                b_success=float(b["stable_success_rate"]),
                a_invalid=float(a["invalid_physics_rate"]),
                b_invalid=float(b["invalid_physics_rate"]),
                a_only=paired["a_only_success"],
                b_only=paired["b_only_success"],
            )
        )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    a_report_path = repo_path(args.a_report)
    a_report = _read_json(a_report_path)
    a_by_key = {row["key"]: row for row in a_report["groups"]}

    def run_group(index: int, key: str) -> dict[str, Any]:
        group = GROUPS[key]
        arm_a = a_by_key[key]
        checkpoint = Path(arm_a["selected_checkpoint"]).resolve()
        step = int(arm_a["selected_checkpoint_step"])
        target = CleanEvaluationTarget(
            key="clean",
            profile=group.clean_eval_profile,
            eval_profile=group.eval_profile,
        )
        output = (
            group.run_dir
            / "clean_model_selection"
            / "formal_clean_100ep_query1_decay0p25"
        )
        arm_b = evaluate(
            checkpoint=checkpoint,
            checkpoint_step=step,
            eval_group=target,
            output=output,
            gpu_id=group.gpu_id,
            seed_start=args.seed_start,
            episodes=args.episodes,
            max_steps=args.max_steps,
            workers=args.workers,
            base_port=args.base_port + index * 100,
            temporal_ensemble_decay=0.25,
            query_interval=1,
        )
        arm_a_root = (
            group.run_dir / "clean_model_selection" / "formal_clean_100ep"
        )
        return {
            "key": key,
            "label": group.label,
            "checkpoint_step": step,
            "checkpoint": str(checkpoint),
            "arm_a": arm_a["formal_clean_evaluation"],
            "arm_b": arm_b,
            "paired": _paired_counts(
                arm_a_root / "episodes.jsonl", output / "episodes.jsonl"
            ),
        }

    keys = list(args.groups)
    with ThreadPoolExecutor(max_workers=len(keys)) as executor:
        rows = list(executor.map(lambda item: run_group(*item), enumerate(keys)))
    report_root = repo_path(args.report_root)
    report_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(report_root / "summary.json", {"groups": rows})
    _write_report(rows, report_root / "summary_zh.md")
    print(f"[action-execution-ab] complete: {report_root}", flush=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=tuple(GROUPS), default=list(GROUPS))
    parser.add_argument("--a-report", type=Path, default=A_REPORT)
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--seed-start", type=int, default=430000)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--base-port", type=int, default=25000)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if min(args.episodes, args.max_steps, args.workers) <= 0:
        raise SystemExit("episodes, max_steps, and workers must be positive")
    run(args)


if __name__ == "__main__":
    main()
