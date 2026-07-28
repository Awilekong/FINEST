"""Replay directional contact recovery against an existing deployment JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from sim2real.config import load_deployment_config
from sim2real.contact import ContactDecision, ContactRecoverySupervisor
from sim2real.transforms import compose_pose_wxyz


def _decision_dict(decision: ContactDecision) -> dict[str, Any]:
    return {
        "mode": decision.mode.value,
        "translation_m": decision.translation_m.tolist(),
        "compressive_force_n": decision.compressive_force_n,
        "signed_axial_force_n": decision.signed_axial_force_n,
        "lateral_force_norm_n": decision.lateral_force_norm_n,
        "requested_inward_step_m": decision.requested_inward_step_m,
        "inward_motion_blocked": decision.inward_motion_blocked,
        "unloading": decision.unloading,
        "entered_recovery": decision.entered_recovery,
        "exited_recovery": decision.exited_recovery,
        "recovery_step": decision.recovery_step,
        "emergency_reason": decision.emergency_reason,
    }


def replay(config_path: str | Path, input_path: str | Path) -> list[dict[str, Any]]:
    config = load_deployment_config(config_path)
    supervisor = ContactRecoverySupervisor(config.contact_recovery)
    rows: list[dict[str, Any]] = []
    with Path(input_path).expanduser().resolve().open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            source = json.loads(line)
            if "processed_wrench" not in source:
                continue
            policy_target = source.get(
                "policy_target_fingertip_pose_base",
                source.get("target_fingertip_pose_base"),
            )
            if policy_target is None or "api_pose_base" not in source:
                continue
            fingertip = compose_pose_wxyz(
                source["api_pose_base"],
                config.calibration.policy_from_api_pose,
            )
            desired_translation = (
                np.asarray(policy_target[:3], dtype=np.float64) - fingertip[:3]
            )
            decision = supervisor.step(
                desired_translation,
                source["processed_wrench"],
            )
            rows.append(
                {
                    "source_line": line_number,
                    "step": source.get("step"),
                    "elapsed_s": source.get("elapsed_s"),
                    "desired_translation_m": desired_translation.tolist(),
                    "contact_recovery": _decision_dict(decision),
                }
            )
    return rows


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    recovery_rows = [
        row for row in rows if row["contact_recovery"]["mode"] == "recovery"
    ]
    blocked_inward_m = sum(
        float(row["contact_recovery"]["requested_inward_step_m"])
        for row in recovery_rows
        if row["contact_recovery"]["inward_motion_blocked"]
    )
    emergency_rows = [
        row for row in rows if row["contact_recovery"]["emergency_reason"] is not None
    ]
    first = recovery_rows[0] if recovery_rows else None
    return {
        "processed_rows": len(rows),
        "recovery_rows": len(recovery_rows),
        "first_recovery_step": None if first is None else first.get("step"),
        "first_recovery_elapsed_s": (None if first is None else first.get("elapsed_s")),
        "blocked_inward_motion_m": blocked_inward_m,
        "first_emergency": None if not emergency_rows else emergency_rows[0],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = replay(args.config, args.input)
    if args.output is not None:
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps(_summary(rows), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
