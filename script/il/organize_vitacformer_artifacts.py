"""Build a non-destructive, centralized ViTacFormer artifact archive."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from benchmark.common import atomic_write_json, repo_path

DEFAULT_OUTPUT = Path("outputs/vitacformer/artifacts")
SOURCE_ROOTS = {
    "current": Path("policy/ViTacFormer"),
    "runtime_outputs": Path("outputs/vitacformer"),
    "evaluation_results": Path("eval_result/vitacformer"),
}
VIDEO_SUFFIXES = {".mp4", ".webm"}
REPORT_SUFFIXES = {".json", ".md", ".png", ".yaml", ".yml"}
RUN_REPORT_NAMES = {
    "aggregate_summary.json",
    "resolved_config.yaml",
    "selection.json",
    "summary.json",
}


def _inside(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
    except ValueError:
        return False
    return True


def _iter_files(root: Path, destination: Path) -> Iterable[Path]:
    if not root.is_dir():
        return
    for path in root.rglob("*"):
        if path.is_file() and not _inside(path, destination):
            yield path


def _archive_file(
    source: Path,
    *,
    source_root: Path,
    namespace: str,
    category: str,
    destination: Path,
) -> dict[str, object]:
    relative = source.relative_to(source_root)
    archived = destination / category / namespace / relative
    archived.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, archived)
    stat = source.stat()
    return {
        "namespace": namespace,
        "source": str(source.resolve()),
        "archived": str(archived.resolve()),
        "relative_source": relative.as_posix(),
        "size_bytes": stat.st_size,
        "modified_utc": datetime.fromtimestamp(
            stat.st_mtime, tz=timezone.utc
        ).isoformat(),
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _video_category(path: Path) -> str:
    value = path.as_posix().lower()
    if "best_checkpoint" in value or "best_eval" in value:
        return "best"
    if "formal" in value:
        return "formal"
    if "/refine/" in value:
        return "refine"
    if "/screen/" in value:
        return "screen"
    if "failure" in value:
        return "failure"
    return "other"


def _collect_checkpoint_runs() -> list[dict[str, object]]:
    grouped: dict[tuple[str, Path], list[tuple[int, Path]]] = defaultdict(list)
    for namespace in ("current",):
        root = repo_path(SOURCE_ROOTS[namespace])
        if not root.is_dir():
            continue
        for checkpoint in root.rglob("step_*.pt"):
            if checkpoint.parent.name != "checkpoints":
                continue
            text = checkpoint.stem.removeprefix("step_")
            if text.isdigit():
                grouped[(namespace, checkpoint.parent.parent)].append(
                    (int(text), checkpoint)
                )
    rows = []
    for (namespace, run), checkpoints in sorted(
        grouped.items(), key=lambda item: (item[0][0], str(item[0][1]))
    ):
        checkpoints.sort()
        selection_directories = sorted(
            path.name
            for path in run.iterdir()
            if path.is_dir() and "selection" in path.name
        )
        rows.append(
            {
                "namespace": namespace,
                "run_directory": str(run.resolve()),
                "checkpoint_count": len(checkpoints),
                "first_step": checkpoints[0][0],
                "last_step": checkpoints[-1][0],
                "checkpoint_bytes": sum(path.stat().st_size for _, path in checkpoints),
                "training_complete": (run / "summary.json").is_file(),
                "selection_directories": ",".join(selection_directories),
            }
        )
    return rows


def organize(destination: Path) -> dict[str, object]:
    destination = repo_path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    logs: list[dict[str, object]] = []
    videos: list[dict[str, object]] = []
    reports: list[dict[str, object]] = []
    seen: set[tuple[str, str, str]] = set()

    for namespace, relative_root in SOURCE_ROOTS.items():
        source_root = repo_path(relative_root)
        for source in _iter_files(source_root, destination):
            categories: list[str] = []
            if source.suffix.lower() in VIDEO_SUFFIXES:
                categories.append("videos")
            if source.suffix.lower() == ".log" or source.name == "metrics.jsonl":
                categories.append("logs")
            is_eval_result = namespace == "evaluation_results"
            is_selection_report = "selection" in source.as_posix().lower()
            if (
                source.suffix.lower() in REPORT_SUFFIXES
                and (
                    is_eval_result
                    or source.name in RUN_REPORT_NAMES
                    or is_selection_report
                )
            ):
                categories.append("reports")

            for category in categories:
                identity = (category, namespace, str(source.resolve()))
                if identity in seen:
                    continue
                seen.add(identity)
                record = _archive_file(
                    source,
                    source_root=source_root,
                    namespace=namespace,
                    category=category,
                    destination=destination,
                )
                if category == "videos":
                    record["video_category"] = _video_category(source)
                    videos.append(record)
                elif category == "logs":
                    record["log_kind"] = (
                        "training_metrics"
                        if source.name == "metrics.jsonl"
                        else "text_log"
                    )
                    logs.append(record)
                else:
                    reports.append(record)

    checkpoint_runs = _collect_checkpoint_runs()
    _write_csv(destination / "indexes/logs.csv", logs)
    _write_csv(destination / "indexes/videos.csv", videos)
    _write_csv(destination / "indexes/reports.csv", reports)
    _write_csv(destination / "indexes/checkpoints.csv", checkpoint_runs)
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "destination": str(destination.resolve()),
        "policy": "copy_logs_videos_reports_index_checkpoints_without_copying_weights",
        "counts": {
            "logs": len(logs),
            "videos": len(videos),
            "reports": len(reports),
            "checkpoint_runs": len(checkpoint_runs),
        },
        "bytes": {
            "logs": sum(int(row["size_bytes"]) for row in logs),
            "videos": sum(int(row["size_bytes"]) for row in videos),
            "reports": sum(int(row["size_bytes"]) for row in reports),
            "indexed_checkpoints": sum(
                int(row["checkpoint_bytes"]) for row in checkpoint_runs
            ),
        },
        "sources": {
            key: str(repo_path(value)) for key, value in SOURCE_ROOTS.items()
        },
    }
    atomic_write_json(destination / "inventory.json", summary)
    readme = [
        "# ViTacFormer 实验档案馆",
        "",
        f"更新时间：{summary['generated_utc']}。",
        "",
        "该目录是非破坏性整理结果：训练权重仍保留在原run目录，避免破坏manifest和评测路径；",
        "训练日志、训练metrics、评测报告及视频按实现版本和原相对路径集中复制到这里。",
        "脚本可重复执行，正在运行的实验结束后再次执行会刷新日志并补齐新视频。",
        "",
        "## 目录",
        "",
        "- `logs/`：训练日志、评测日志和每个run的`metrics.jsonl`。",
        "- `videos/`：所有已生成ViTacFormer评测视频。",
        "- `reports/`：summary、selection、配置快照和评测图。",
        "- `indexes/`：日志、视频、报告和checkpoint run的CSV索引。",
        "- `inventory.json`：机器可读汇总。",
        "",
        "## 实现版本映射",
        "",
        "- `current/`：当前 `policy/ViTacFormer` 产生的文件。",
        "- `runtime_outputs/`：仓库级 `outputs/vitacformer` 启动日志和汇总。",
        "- `evaluation_results/`：仓库级 `eval_result/vitacformer` 最终评测结果。",
        "",
        "视频优先查看 `indexes/videos.csv` 的 `video_category=best` 或 `formal`；",
        "训练状态及权重原路径查看 `indexes/checkpoints.csv`。",
        "",
        "## 数量",
        "",
        f"- 日志：{len(logs)}",
        f"- 视频：{len(videos)}",
        f"- 报告：{len(reports)}",
        f"- checkpoint runs：{len(checkpoint_runs)}（仅索引，不复制权重）",
        "",
        "## 原始权重位置",
        "",
        "- 当前版：`policy/ViTacFormer/checkpoints/`",
    ]
    (destination / "README.md").write_text(
        "\n".join(readme) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    summary = organize(args.output)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
