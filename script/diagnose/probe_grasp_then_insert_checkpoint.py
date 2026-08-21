#!/usr/bin/env python3
"""Probe one MJLab checkpoint through grasp, handoff, and RL insertion."""

from __future__ import annotations

import argparse
import json
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.collection import batch_observation
from benchmark.config import load_config
from benchmark.grasp_planning import DemonstrationPhase, PlanningFailure
from benchmark.mjlab_runtime import (
    MjlabGraspThenInsertAdapter,
    make_mjlab_collection_runtime,
)


def _support_contact_metrics(adapter: MjlabGraspThenInsertAdapter) -> dict[str, Any]:
    import torch

    contact = adapter.state.data.contact
    active = torch.arange(contact.type.shape[0], device=adapter.state.device) < (
        adapter.state.data.nacon[0]
    )
    valid = active & (contact.type > 0) & (contact.worldid == 0)
    safe = contact.geom.clamp(0, adapter.state.model.ngeom - 1)
    body0 = adapter._geom_body[safe[:, 0]]
    body1 = adapter._geom_body[safe[:, 1]]
    peg = adapter._body_ids["peg"]
    result: dict[str, Any] = {}
    for name in ("table", "fixture"):
        support = adapter._body_ids[name]
        if support is None:
            result[name] = {"count": 0, "penetrating_count": 0, "min_dist_m": None}
            continue
        mask = valid & (
            ((body0 == peg) & (body1 == support))
            | ((body1 == peg) & (body0 == support))
        )
        distances = contact.dist[mask]
        result[name] = {
            "count": int(mask.sum().item()),
            "penetrating_count": int((distances <= 1.0e-5).sum().item()),
            "min_dist_m": (
                float(distances.min().item()) if distances.numel() else None
            ),
        }
    return result


def _lift_metrics(adapter: MjlabGraspThenInsertAdapter) -> dict[str, Any]:
    position = np.asarray(
        adapter.state.data.site_xpos[0, adapter.state.pinch_site_id]
        .detach()
        .cpu(),
        dtype=np.float64,
    )
    target = adapter._grasp_position + np.asarray(
        [0.0, 0.0, float(adapter.config["lift_clearance_m"])],
        dtype=np.float64,
    )
    snapshot = adapter.env.rollout_snapshot()
    position_error = float(np.linalg.norm(position - target))
    grasp_established = adapter.grasp_established()
    motion_stable = adapter._motion_stable()
    return {
        "position_error_m": position_error,
        "finger_contact_count": len(adapter._finger_contacts()),
        "grasp_established": grasp_established,
        "motion_stable": motion_stable,
        "ready": bool(
            position_error <= float(adapter.config["position_tolerance_m"])
            and grasp_established
            and motion_stable
        ),
        "eef_linear_speed_m_s": float(np.linalg.norm(snapshot.eef_linvel)),
        "eef_angular_speed_rad_s": float(np.linalg.norm(snapshot.eef_angvel)),
        "support_contacts": _support_contact_metrics(adapter),
    }


def probe(args: argparse.Namespace) -> dict[str, Any]:
    collect_config = load_config(args.collect_config)
    grasp_config = dict(collect_config.get("grasp_planning") or {})
    if args.position_tolerance_m is not None:
        grasp_config["position_tolerance_m"] = args.position_tolerance_m
    vec, policy, environment = make_mjlab_collection_runtime(
        checkpoint=args.checkpoint,
        seed=args.seed,
        device=args.device,
        camera_keys=(),
        include_grasp_fixture=True,
    )
    result: dict[str, Any] = {
        "checkpoint": str(args.checkpoint.resolve()),
        "seed": args.seed,
        "planning_success": False,
        "handoff_success": False,
        "insertion_success": False,
        "phases": [],
    }
    try:
        vec.seed(args.seed)
        observation = vec.reset()
        adapter = MjlabGraspThenInsertAdapter(environment, grasp_config)
        result["asset_id"] = environment.rollout_snapshot().asset_id
        result["has_grasp_fixture"] = adapter._fixture_body_id is not None
        planned = adapter.prepare(args.seed)
        result["resolved_grasp_config"] = adapter.config

        for phase, phase_steps in groupby(planned, key=lambda step: step.phase):
            phase_result: dict[str, Any] = {
                "phase": phase.name.lower(),
                "requires_completion": adapter.phase_requires_completion(phase),
                "completed": not adapter.phase_requires_completion(phase),
                "steps": 0,
            }
            lift_samples: list[dict[str, Any]] = []
            for planned_step in phase_steps:
                action = adapter.before_step(planned_step)
                _, _, done, infos = vec.step(action[None, :6])
                phase_result["steps"] += 1
                if bool(done[0]):
                    info = infos[0]
                    raise PlanningFailure(
                        str(info.get("invalid_physics_reason") or "environment_done"),
                        "planning environment terminated",
                    )
                adapter.validate_runtime_collision(phase)
                if phase == DemonstrationPhase.LIFT:
                    lift_samples.append(_lift_metrics(adapter))
                if adapter.phase_complete(phase):
                    phase_result["completed"] = True
                    break
            if lift_samples:
                ready_streak = 0
                max_ready_streak = 0
                for sample in lift_samples:
                    ready_streak = ready_streak + 1 if sample["ready"] else 0
                    max_ready_streak = max(max_ready_streak, ready_streak)
                phase_result["lift_final"] = lift_samples[-1]
                phase_result["lift_min_position_error_m"] = min(
                    sample["position_error_m"] for sample in lift_samples
                )
                phase_result["lift_max_finger_contacts"] = max(
                    sample["finger_contact_count"] for sample in lift_samples
                )
                phase_result["lift_ever_grasp_established"] = any(
                    sample["grasp_established"] for sample in lift_samples
                )
                phase_result["lift_ever_motion_stable"] = any(
                    sample["motion_stable"] for sample in lift_samples
                )
                phase_result["lift_ready_sample_count"] = sum(
                    sample["ready"] for sample in lift_samples
                )
                phase_result["lift_max_ready_streak"] = max_ready_streak
            result["phases"].append(phase_result)
            if not phase_result["completed"]:
                adapter.require_phase_complete(phase)

        result["planning_success"] = True
        result["handoff_diagnostics"] = adapter.handoff_diagnostics()
        adapter.validate_and_restore_handoff()
        result["handoff_success"] = True
        raw_observation = batch_observation(adapter.raw_observation())
        observation = vec.normalize_obs(raw_observation)

        stable_steps = 0
        for step_index in range(args.max_insert_steps):
            action, _ = policy.predict(
                observation,
                episode_start=np.asarray([step_index == 0], dtype=bool),
                deterministic=True,
            )
            observation, _, done, infos = vec.step(action)
            info = infos[0]
            success = bool(info.get("is_success", info.get("succeed", False)))
            stable_steps = stable_steps + 1 if success else 0
            if stable_steps >= args.stable_success_steps:
                result["insertion_success"] = True
                result["stable_success_step"] = step_index
                break
            if bool(done[0]):
                result["insertion_termination"] = str(
                    info.get("invalid_physics_reason")
                    or "environment_truncated"
                    if info.get("TimeLimit.truncated", False)
                    else "environment_terminated"
                )
                break
        result["insertion_steps"] = step_index + 1
    except PlanningFailure as error:
        result["failure_reason"] = error.reason
        result["failure_detail"] = error.detail
    finally:
        environment.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--collect-config",
        type=Path,
        default=Path("config/benchmark/collect_connector_grasp_then_insert_100_gpu1.yaml"),
    )
    parser.add_argument("--seed", type=int, default=200000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-insert-steps", type=int, default=500)
    parser.add_argument("--stable-success-steps", type=int, default=30)
    parser.add_argument("--position-tolerance-m", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = probe(args)
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    print(payload)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
