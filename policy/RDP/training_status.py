"""Print one compact line for newly completed RDP training epochs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _latest_completed_record(path: Path) -> dict[str, float | int] | None:
    if not path.is_file():
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    for line in reversed(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "epoch" in record and "train_loss" in record and "val_loss" in record:
            return record
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--state-file", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    record = _latest_completed_record(args.log)
    if record is None:
        return
    epoch = int(record["epoch"])
    previous = -1
    if args.state_file.is_file():
        try:
            previous = int(args.state_file.read_text(encoding="utf-8").strip())
        except ValueError:
            previous = -1
    if epoch <= previous:
        return
    if not args.force and epoch != 0 and (epoch + 1) % args.every != 0:
        return

    args.state_file.parent.mkdir(parents=True, exist_ok=True)
    args.state_file.write_text(str(epoch), encoding="utf-8")
    fields = [
        f"[RDP] {args.stage}",
        f"epoch={epoch}",
        f"train_loss={float(record['train_loss']):.6g}",
        f"val_loss={float(record['val_loss']):.6g}",
    ]
    if "train_action_mse_error" in record:
        fields.append(
            f"action_mse={float(record['train_action_mse_error']):.6g}"
        )
    print(" ".join(fields))


if __name__ == "__main__":
    main()
