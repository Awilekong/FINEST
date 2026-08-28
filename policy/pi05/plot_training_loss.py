"""Render training-loss curves from pi05 task logs (live or archived).

Accepts both plain text logs (the `tee` capture produced by the training
wrapper) and Volcano-exported CSV logs. Multiple --log paths are merged by
step, so an archived pre-resume log and the live continuation log can be
plotted as one continuous curve. Falls back to writing a CSV sidecar when
matplotlib is unavailable.
"""

from __future__ import annotations

import argparse
import csv
import io
import re
from pathlib import Path

_LINE_PATTERN = re.compile(
    r"step=(\d+)/(\d+) \((\d+\.\d+)%\)\s+loss=([\d.eE+-]+)"
)


def parse_log(path: Path) -> list[tuple[int, float]]:
    content = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".csv":
        rows = [
            (row.get("__content__") or "")
            for row in csv.DictReader(io.StringIO(content))
        ]
    else:
        rows = content.splitlines()
    parsed: list[tuple[int, float]] = []
    for line in rows:
        match = _LINE_PATTERN.search(line)
        if match:
            parsed.append((int(match.group(1)), float(match.group(4))))
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    merged: dict[int, float] = {}
    for path in args.log:
        for step, loss in parse_log(path):
            merged[step] = loss
    if not merged:
        raise SystemExit(f"no loss lines found in {[str(p) for p in args.log]}")

    steps = sorted(merged)
    losses = [merged[step] for step in steps]
    args.out.parent.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        csv_path = args.out.with_suffix(".csv")
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["step", "loss"])
            writer.writerows(zip(steps, losses, strict=True))
        raise SystemExit(f"matplotlib unavailable; wrote {csv_path}")

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    ax.plot(steps, losses, lw=1.5, color="#1f77b4")
    ax.set_yscale("log")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss (log scale)")
    ax.set_title(
        f"pi05 gear_assembly training loss "
        f"(n={len(steps)}, last={losses[-1]:.4f} @ step {steps[-1]})"
    )
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"wrote {args.out} ({len(steps)} points, last loss={losses[-1]:.4f})")


if __name__ == "__main__":
    main()
