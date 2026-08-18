from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
ITER_RE = re.compile(
    r"\[ForceBench MJLab\] iteration (?P<iteration>\d+)/(?:\d+) \| "
    r"steps (?P<steps>[^/]+)/[^ ]+ \((?P<progress>[0-9.]+)%\)"
)
TASK_RE = re.compile(
    r"\[TASK\]\s+SUCCESS (?P<success>[0-9.]+)% \| raw return "
    r"(?P<return>-?[0-9.]+) \| length (?P<length>[0-9.]+)"
)
OPT_RE = re.compile(
    r"\[OPT\]\s+KL (?P<kl>[0-9.eE+-]+)/(?P<kl_target>[0-9.eE+-]+) \| "
    r"LR (?P<lr>[0-9.eE+-]+) \| clip (?P<clip>[0-9.]+)% \| "
    r"action std (?P<std>[0-9.]+)"
)
VALUE_RE = re.compile(
    r"\[VALUE\]\s+explained (?P<explained>-?[0-9.]+)% \| "
    r"value loss (?P<value_loss>-?[0-9.eE+-]+) \| "
    r"policy loss (?P<policy_loss>-?[0-9.eE+-]+) \| "
    r"grad pre-clip (?P<grad>-?[0-9.eE+-]+)"
)
PERF_RE = re.compile(r"\[PERF\]\s+(?P<fps>[0-9,]+) steps/s")
PHYSICS_RE = re.compile(
    r"\[PHYSICS\]\s+OK \| invalid (?P<invalid>\d+) \| "
    r"emergency (?P<emergency>\d+) \| peer truncations (?P<peer>\d+)"
)


def _scalar(value: str) -> float:
    text = value.strip().replace(",", "")
    scale = 1.0
    if text.endswith("K"):
        scale = 1e3
        text = text[:-1]
    elif text.endswith("M"):
        scale = 1e6
        text = text[:-1]
    elif text.endswith("B"):
        scale = 1e9
        text = text[:-1]
    return float(text) * scale


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _float(row: dict[str, Any], key: str, default: float = math.nan) -> float:
    value = row.get(key)
    if value is None or value == "":
        return default
    return float(value)


def _correct_failure_reason(row: dict[str, Any]) -> str:
    invalid = _bool(row["invalid_physics"])
    strict = _bool(row["strict_success"])
    if invalid:
        return "invalid_physics"
    if strict:
        return "strict_success"
    if _float(row, "final_root_xy_m") >= 0.0025:
        return "xy_not_aligned"
    if _float(row, "final_root_z_m") >= 0.0015:
        return "not_fully_inserted"
    return str(row.get("failure_reason") or "other_failure")


def _correct_eval_rows(source: Path, destination: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    with source.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No episode rows in {source}")

    corrected: list[dict[str, Any]] = []
    overlap = 0
    strict_overlap = 0
    for row in rows:
        raw_success = _bool(row["success"])
        raw_strict = _bool(row["strict_success"])
        invalid = _bool(row["invalid_physics"])
        overlap += int(raw_success and invalid)
        strict_overlap += int(raw_strict and invalid)
        item = dict(row)
        item["raw_success"] = raw_success
        item["raw_strict_success"] = raw_strict
        item["success"] = raw_success and not invalid
        item["strict_success"] = raw_strict and not invalid
        item["failure_reason"] = _correct_failure_reason(item)
        corrected.append(item)

    fieldnames = list(corrected[0])
    for key in ("raw_success", "raw_strict_success"):
        if key not in fieldnames:
            fieldnames.append(key)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(corrected)
    return corrected, {
        "invalid_success_overlap_episodes": overlap,
        "invalid_strict_success_overlap_episodes": strict_overlap,
    }


def _mean(rows: Iterable[dict[str, Any]], key: str) -> float:
    values = [_float(row, key) for row in rows]
    values = [value for value in values if math.isfinite(value)]
    return sum(values) / len(values) if values else math.nan


def _max(rows: Iterable[dict[str, Any]], key: str) -> float:
    values = [_float(row, key) for row in rows]
    values = [value for value in values if math.isfinite(value)]
    return max(values) if values else math.nan


def _correct_summary(
    source_summary: Path,
    rows: list[dict[str, Any]],
    overlap: dict[str, int],
    destination: Path,
) -> dict[str, Any]:
    summary = json.loads(source_summary.read_text(encoding="utf-8"))
    n = len(rows)
    successes = sum(_bool(row["success"]) for row in rows)
    strict_successes = sum(_bool(row["strict_success"]) for row in rows)
    invalid = sum(_bool(row["invalid_physics"]) for row in rows)
    completed = sum(_bool(row.get("completed", True)) for row in rows)
    reasons = Counter(str(row["failure_reason"]) for row in rows)

    summary.update(
        {
            "evaluation_protocol": "independent_single_env_v1_invalid_precedence",
            "peer_censoring_safe": True,
            "episodes": n,
            "successes": successes,
            "success_rate": successes / n,
            "strict_successes": strict_successes,
            "strict_success_rate": strict_successes / n,
            "invalid_physics_episodes": invalid,
            "invalid_physics_rate": invalid / n,
            "completed_rate": completed / n,
            "mean_episode_return": _mean(rows, "return"),
            "mean_episode_length": _mean(rows, "length"),
            "mean_final_root_xy_m": _mean(rows, "final_root_xy_m"),
            "mean_final_root_z_m": _mean(rows, "final_root_z_m"),
            "mean_final_tip_xy_m": _mean(rows, "final_tip_xy_m"),
            "mean_final_tip_z_m": _mean(rows, "final_tip_z_m"),
            "mean_final_yaw_error_deg": math.degrees(
                _mean(rows, "final_yaw_error_rad")
            ),
            "max_peg_socket_penetration_m": _max(
                rows, "max_peg_socket_penetration_m"
            ),
            "max_wrist_force_n": _max(rows, "max_wrist_force_n"),
            "failure_reason_counts": dict(sorted(reasons.items())),
            **overlap,
        }
    )
    destination.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def _parse_training_log(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = ANSI_RE.sub("", raw_line)
        match = ITER_RE.search(line)
        if match:
            if current is not None:
                records.append(current)
            current = {
                "iteration": int(match.group("iteration")),
                "steps": _scalar(match.group("steps")),
                "progress_percent": float(match.group("progress")),
            }
            continue
        if current is None:
            continue
        match = TASK_RE.search(line)
        if match:
            current.update(
                {
                    "success_rate": float(match.group("success")) / 100.0,
                    "raw_return": float(match.group("return")),
                    "episode_length": float(match.group("length")),
                }
            )
            continue
        match = OPT_RE.search(line)
        if match:
            current.update(
                {
                    "kl": float(match.group("kl")),
                    "kl_target": float(match.group("kl_target")),
                    "learning_rate": float(match.group("lr")),
                    "clip_fraction": float(match.group("clip")) / 100.0,
                    "action_std": float(match.group("std")),
                }
            )
            continue
        match = VALUE_RE.search(line)
        if match:
            current.update(
                {
                    "explained_variance": float(match.group("explained")) / 100.0,
                    "value_loss": float(match.group("value_loss")),
                    "policy_loss": float(match.group("policy_loss")),
                    "grad_pre_clip": float(match.group("grad")),
                }
            )
            continue
        match = PERF_RE.search(line)
        if match:
            current["steps_per_second"] = int(match.group("fps").replace(",", ""))
            continue
        match = PHYSICS_RE.search(line)
        if match:
            current.update(
                {
                    "invalid_envs": int(match.group("invalid")),
                    "emergency_resets": int(match.group("emergency")),
                    "peer_truncations": int(match.group("peer")),
                }
            )
    if current is not None:
        records.append(current)
    return [record for record in records if "success_rate" in record]


def _write_training_csv(records: list[dict[str, Any]], path: Path) -> None:
    if not records:
        return
    fields: list[str] = []
    for record in records:
        for key in record:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def _plot_outputs(records: list[dict[str, Any]], rows: list[dict[str, Any]], out: Path) -> list[Path]:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - runtime convenience
        print(f"[finalize] matplotlib unavailable; plots skipped: {exc}")
        return []

    outputs: list[Path] = []
    if records:
        steps_m = [float(row["steps"]) / 1e6 for row in records]
        success = [float(row["success_rate"]) * 100.0 for row in records]
        returns = [float(row["raw_return"]) for row in records]

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(steps_m, success)
        ax.set_xlabel("Environment steps (M)")
        ax.set_ylabel("Rolling training success (%)")
        ax.set_ylim(-2, 102)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        path = out / "training_success_curve.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        outputs.append(path)

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(steps_m, returns)
        ax.set_xlabel("Environment steps (M)")
        ax.set_ylabel("Rolling raw episode return")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        path = out / "training_return_curve.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        outputs.append(path)

        if all("kl" in row and "action_std" in row for row in records):
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.plot(steps_m, [float(row["kl"]) for row in records], label="KL")
            ax.plot(
                steps_m,
                [float(row["kl_target"]) for row in records],
                linestyle="--",
                label="target KL",
            )
            ax.set_xlabel("Environment steps (M)")
            ax.set_ylabel("KL")
            ax.grid(True, alpha=0.25)
            ax.legend()
            fig.tight_layout()
            path = out / "training_kl_curve.png"
            fig.savefig(path, dpi=180)
            plt.close(fig)
            outputs.append(path)

            fig, ax = plt.subplots(figsize=(9, 5))
            ax.plot(steps_m, [float(row["action_std"]) for row in records])
            ax.set_xlabel("Environment steps (M)")
            ax.set_ylabel("Action std")
            ax.grid(True, alpha=0.25)
            fig.tight_layout()
            path = out / "training_action_std_curve.png"
            fig.savefig(path, dpi=180)
            plt.close(fig)
            outputs.append(path)

    counts = Counter(str(row["failure_reason"]) for row in rows if row["failure_reason"] != "strict_success")
    if counts:
        fig, ax = plt.subplots(figsize=(8, 5))
        labels = list(counts)
        values = [counts[label] for label in labels]
        ax.bar(labels, values)
        ax.set_ylabel("Episodes")
        ax.set_title("Final evaluation failure reasons")
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        path = out / "final_failure_reasons.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        outputs.append(path)
    return outputs


def _select_video_episodes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selections: list[dict[str, Any]] = []
    successes = [row for row in rows if _bool(row["strict_success"])]
    # Prefer clean successes among the first 32 episodes so exact replay is fast.
    early_successes = [row for row in successes if int(row["episode"]) < 32] or successes
    early_successes = sorted(
        early_successes,
        key=lambda row: (
            _float(row, "final_root_xy_m"),
            abs(_float(row, "final_yaw_error_rad")),
            int(row["episode"]),
        ),
    )
    for row in early_successes[:2]:
        selections.append(
            {
                "episode": int(row["episode"]),
                "label": "clean_success",
                "failure_reason": "strict_success",
            }
        )

    for reason in ("not_fully_inserted", "xy_not_aligned", "invalid_physics", "other_failure"):
        candidates = [row for row in rows if row["failure_reason"] == reason]
        if candidates:
            row = min(candidates, key=lambda item: int(item["episode"]))
            selections.append(
                {
                    "episode": int(row["episode"]),
                    "label": reason,
                    "failure_reason": reason,
                }
            )
    # De-duplicate while preserving labels/order.
    seen: set[int] = set()
    unique: list[dict[str, Any]] = []
    for item in selections:
        if item["episode"] not in seen:
            seen.add(item["episode"])
            unique.append(item)
    return unique


def _find_training_log(run_dir: Path, explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit.expanduser().resolve()
    root = run_dir.parents[4] / "charger_tabletop_fixed_v1_preflight"
    candidates = list(root.glob("*/full_training.log")) if root.is_dir() else []
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_markdown(
    *,
    path: Path,
    run_dir: Path,
    checkpoint: Path,
    source_summary: dict[str, Any],
    summary: dict[str, Any],
    training_records: list[dict[str, Any]],
    selections: list[dict[str, Any]],
) -> None:
    old_rate = float(source_summary.get("strict_success_rate", math.nan))
    new_rate = float(summary["strict_success_rate"])
    lines = [
        "# Charger tabletop-fixed v1 — final result",
        "",
        f"- Run: `{run_dir}`",
        f"- Checkpoint: `{checkpoint}`",
        f"- Checkpoint steps: {int(summary.get('checkpoint_timesteps', 0)):,}",
        f"- Formal protocol: `{summary['evaluation_protocol']}`",
        f"- Episodes: {summary['episodes']}",
        f"- Strict successes: {summary['strict_successes']}/{summary['episodes']} ({new_rate:.2%})",
        f"- Invalid-physics episodes: {summary['invalid_physics_episodes']}/{summary['episodes']} ({summary['invalid_physics_rate']:.2%})",
        f"- Mean episode return: {summary['mean_episode_return']:.2f}",
        f"- Mean episode length: {summary['mean_episode_length']:.1f}",
        f"- Mean final root XY: {summary['mean_final_root_xy_m'] * 1000:.3f} mm",
        f"- Mean final root Z: {summary['mean_final_root_z_m'] * 1000:.3f} mm",
        f"- Mean final yaw error: {summary['mean_final_yaw_error_deg']:.3f} deg",
        f"- Max wrist force: {summary['max_wrist_force_n']:.2f} N",
        "",
        "## Evaluation semantics correction",
        "",
        "Invalid physics takes precedence over success, matching the training logger. "
        "The original post-hoc evaluator could count an episode as both strict-success and invalid.",
        f"- Original reported strict success: {old_rate:.2%}",
        f"- Invalid + strict-success overlaps removed: {summary['invalid_strict_success_overlap_episodes']}",
        f"- Corrected strict success: {new_rate:.2%}",
        "",
        "## Failure reasons",
        "",
    ]
    for reason, count in summary["failure_reason_counts"].items():
        lines.append(f"- `{reason}`: {count}")
    if training_records:
        final = training_records[-1]
        lines.extend(
            [
                "",
                "## Final training window",
                "",
                f"- Steps: {int(final['steps']):,}",
                f"- Rolling success: {float(final['success_rate']):.1%}",
                f"- Raw return: {float(final['raw_return']):.2f}",
                f"- Action std: {float(final.get('action_std', math.nan)):.3f}",
                f"- KL: {float(final.get('kl', math.nan)):.5f}",
            ]
        )
    if selections:
        lines.extend(["", "## Selected video episodes", ""])
        for item in selections:
            lines.append(f"- episode {item['episode']}: `{item['label']}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, default=None)
    parser.add_argument("--training-log", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    eval_dir = (
        args.eval_dir.expanduser().resolve()
        if args.eval_dir is not None
        else run_dir / "posthoc_eval" / "deterministic_1env_256"
    )
    checkpoint = (
        args.checkpoint.expanduser().resolve()
        if args.checkpoint is not None
        else run_dir / "checkpoints" / "model_2929.pt"
    )
    source_csv = eval_dir / "episode_metrics.csv"
    source_json = eval_dir / "summary.json"
    for path in (source_csv, source_json, checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)

    out = run_dir / "final_result"
    out.mkdir(parents=True, exist_ok=True)
    corrected_csv = out / "final_eval_256_episodes_corrected.csv"
    rows, overlap = _correct_eval_rows(source_csv, corrected_csv)
    source_summary = json.loads(source_json.read_text(encoding="utf-8"))
    summary = _correct_summary(
        source_json,
        rows,
        overlap,
        out / "final_eval_256_corrected.json",
    )

    final_model = out / "charger_tabletop_fixed_30m.pt"
    shutil.copy2(checkpoint, final_model)
    (out / "charger_tabletop_fixed_30m.sha256").write_text(
        f"{_sha256(final_model)}  {final_model.name}\n", encoding="utf-8"
    )

    training_log = _find_training_log(run_dir, args.training_log)
    records: list[dict[str, Any]] = []
    if training_log is not None and training_log.is_file():
        records = _parse_training_log(training_log)
        _write_training_csv(records, out / "training_curve.csv")
        print(f"[finalize] training log: {training_log}")
    else:
        print("[finalize] training log not found; training curves skipped")

    selections = _select_video_episodes(rows)
    (out / "selected_video_episodes.json").write_text(
        json.dumps(selections, indent=2) + "\n", encoding="utf-8"
    )
    _plot_outputs(records, rows, out)
    _write_markdown(
        path=out / "FINAL_RESULT.md",
        run_dir=run_dir,
        checkpoint=checkpoint,
        source_summary=source_summary,
        summary=summary,
        training_records=records,
        selections=selections,
    )

    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"[finalize] output: {out}")
    print("[finalize] selected video episodes:")
    for item in selections:
        print(f"  episode {item['episode']:03d}: {item['label']}")


if __name__ == "__main__":
    main()
