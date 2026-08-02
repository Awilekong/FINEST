"""Fail closed when a paired intervention smoke violates causal controls."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from envs.rl.analysis.intervention_validation import (
    validate_feature_smoke,
    validate_memory_smoke,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("memory", "feature"), required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1.0e-5)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    validator = (
        validate_memory_smoke if args.kind == "memory" else validate_feature_smoke
    )
    issues = validator(summary, tolerance=args.tolerance)
    print(json.dumps({"kind": args.kind, "passed": not issues, "issues": issues}, indent=2))
    if issues:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
