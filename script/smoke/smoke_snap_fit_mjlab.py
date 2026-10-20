#!/usr/bin/env python3
"""Exercise the complete snap-through and retention sequence on MJLab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.common.profile import compose_profile  # noqa: E402
from envs.rl.mjlab.config import resolved_config, task_config  # noqa: E402
from envs.rl.mjlab.env import (  # noqa: E402
    ForceBenchManagerBasedRlEnv,
    make_single_arm_insert_env_cfg,
)


DEFAULT_CONFIG = ROOT / "config/snap_fit_insert/mjlab/default/train.yaml"

_TERMINAL_HOLD_STEPS = 3
_RETENTION_TARGET_MARGIN_N = 0.4
_RETENTION_FEEDFORWARD_M = 1.8e-3
_RETENTION_FORCE_GAIN_M_PER_N = 2.0e-4
_RETENTION_DEFLECTION_RANGE_M = (5.0e-4, 3.0e-3)
_PROBE_FEEDFORWARD_M = 4.2e-3
_PROBE_DEFLECTION_RANGE_M = (1.0e-3, 5.0e-3)
_RETENTION_RECOVERY_DELTA_M = -1.2e-3
_RELEASE_GUARD_FRACTION = 0.82
_FORCE_GUARD_MARGIN_N = 0.4


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a force-aware scripted qualification smoke on MJLab."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=180)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--nominal",
        action="store_true",
        help="Disable hand and yaw reset offsets for a mechanism-only smoke.",
    )
    parser.add_argument(
        "--current-safety-profile",
        action="store_true",
        help="Use the existing larger-delta action scaling for force probing.",
    )
    parser.add_argument(
        "--overforce-probe",
        action="store_true",
        help=(
            "Intentionally exceed the retention overforce dwell in the "
            "stiffest world and verify sticky damage and release."
        ),
    )
    return parser


def _world_delta_action(state, local_delta: torch.Tensor) -> torch.Tensor:
    rotation = state.data.site_xmat[:, state.socket_entry_site_id]
    world_delta = torch.bmm(rotation, local_delta.unsqueeze(-1)).squeeze(-1)
    return world_delta / state.pos_action_threshold


def _retention_force_command(
    measured_force_n: torch.Tensor,
    withdrawal_m: torch.Tensor,
    *,
    target_force_n: float | torch.Tensor,
    retention_high_n: float,
    overforce_threshold_n: float,
    release_distance_m: float,
    feedforward_m: float = _RETENTION_FEEDFORWARD_M,
    deflection_range_m: tuple[float, float] = _RETENTION_DEFLECTION_RANGE_M,
    allow_overforce: bool = False,
) -> torch.Tensor:
    """Map measured force error to a stable controller deflection."""

    force_error_n = target_force_n - measured_force_n
    deflection_m = (
        feedforward_m + force_error_n * _RETENTION_FORCE_GAIN_M_PER_N
    ).clamp(
        deflection_range_m[0],
        deflection_range_m[1],
    )
    force_guard_n = min(
        retention_high_n - _FORCE_GUARD_MARGIN_N,
        overforce_threshold_n - _FORCE_GUARD_MARGIN_N,
    )
    recover = withdrawal_m >= _RELEASE_GUARD_FRACTION * release_distance_m
    if not allow_overforce:
        recover |= measured_force_n >= force_guard_n
    return torch.where(
        recover,
        torch.full_like(deflection_m, _RETENTION_RECOVERY_DELTA_M),
        deflection_m,
    )


def _track_filtered_action(
    desired_action: torch.Tensor,
    applied_action: torch.Tensor,
    ema_factor: float,
) -> torch.Tensor:
    """Compensate the action EMA so phase changes do not leave a pull tail."""

    if not 0.0 < ema_factor <= 1.0:
        raise ValueError("ema_factor must be in (0, 1]")
    raw_action = (desired_action - (1.0 - ema_factor) * applied_action) / ema_factor
    return raw_action.clamp(-1.0, 1.0)


def _update_qualification_streak(
    streak: torch.Tensor,
    current_success: torch.Tensor,
) -> torch.Tensor:
    """Count consecutive current-state successes; transient success resets."""

    return torch.where(current_success, streak + 1, torch.zeros_like(streak))


def main() -> None:
    args = _parser().parse_args()
    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    overrides = [f"runtime.num_envs={args.num_envs}"]
    if args.nominal:
        overrides.extend(
            (
                "environment.reset_randomization.hand_position_m.low=[0,0,0]",
                "environment.reset_randomization.hand_position_m.high=[0,0,0]",
                "environment.reset_randomization.hand_yaw_rad=[0,0]",
                "environment.reset_randomization.socket_yaw_rad=[0,0]",
            )
        )
    _, source = compose_profile(
        config_path,
        overrides=overrides,
        expected_mode="train",
    )
    config = resolved_config(source, mode="train")
    if args.current_safety_profile:
        config["environment"]["safety_profile"] = "current"
    environment = ForceBenchManagerBasedRlEnv(
        make_single_arm_insert_env_cfg(
            task_config(config),
            num_envs=args.num_envs,
            seed=args.seed,
        ),
        device=args.device,
    )
    try:
        observations, _ = environment.reset()
        state = environment.forcebench_state
        if observations["actor"].shape != (args.num_envs, 27):
            raise AssertionError(
                f"unexpected actor shape: {tuple(observations['actor'].shape)}"
            )
        retention_target_force = (
            state.retention_force_band_n[0] + _RETENTION_TARGET_MARGIN_N
        )
        ever_success = torch.zeros(
            args.num_envs,
            device=environment.device,
            dtype=torch.bool,
        )
        qualification_streak = torch.zeros(
            args.num_envs,
            device=environment.device,
            dtype=torch.int64,
        )
        retention_command = torch.zeros(
            args.num_envs,
            device=environment.device,
        )
        probe_world = int(state.retention_stiffness_n_per_m.argmax().item())
        probe_target_force = state.retention_overforce_threshold_n + 0.75
        peak_probe_measured_force = 0.0
        peak_probe_overforce_dwell = 0
        probe_failure_step: int | None = None
        probe_sticky_verified = False
        peak_wrist_force = torch.zeros(args.num_envs, device=environment.device)
        for step in range(args.max_steps):
            depth = state.true_tip_depth_m()
            xy_local = state.tip_xy_error_local_m()
            yaw_error = state.signed_symmetry_yaw_error_rad(source="peg")
            both_latched = state.latch_engaged.all(dim=-1)
            target_seated_depth = state.true_seat_depth_m() - 3.0e-4
            # Do not begin the pull test before reaching the bottom-force band.
            pull_ready = both_latched & (
                state.maximum_tip_depth_m >= target_seated_depth - 5.0e-4
            )
            target_depth = target_seated_depth
            depth_delta = (target_depth - depth).clamp(-1.0e-2, 1.0e-2)
            alignment_ready = (
                torch.linalg.vector_norm(xy_local, dim=-1) <= state.success_xy_m
            ) & (yaw_error.abs() <= state.success_yaw_rad)
            depth_delta = torch.where(
                alignment_ready | pull_ready,
                depth_delta,
                torch.zeros_like(depth_delta),
            )
            local_delta = torch.zeros(
                args.num_envs,
                3,
                device=environment.device,
            )
            local_delta[:, :2] = (-3.0 * xy_local).clamp(-8.0e-3, 8.0e-3)
            # In the pull phase, close the loop on the same filtered axial
            # signal available to the actor.  Small bidirectional deltas avoid
            # integrating an open-loop pull through the randomized spring.
            measured_axial_force = state.measured_axial_force_n()
            withdrawal = (state.maximum_tip_depth_m - depth).clamp_min(0.0)
            pull_command = _retention_force_command(
                measured_axial_force,
                withdrawal,
                target_force_n=retention_target_force,
                retention_high_n=state.retention_force_band_n[1],
                overforce_threshold_n=state.retention_overforce_threshold_n,
                release_distance_m=state.retention_release_distance_m,
            )
            if args.overforce_probe:
                pull_command[probe_world] = _retention_force_command(
                    measured_axial_force[probe_world],
                    withdrawal[probe_world],
                    target_force_n=probe_target_force,
                    retention_high_n=state.retention_force_band_n[1],
                    overforce_threshold_n=state.retention_overforce_threshold_n,
                    release_distance_m=state.retention_release_distance_m,
                    feedforward_m=_PROBE_FEEDFORWARD_M,
                    deflection_range_m=_PROBE_DEFLECTION_RANGE_M,
                    allow_overforce=True,
                )
            retention_command = torch.where(
                pull_ready,
                pull_command,
                torch.zeros_like(pull_command),
            )
            local_delta[:, 2] = torch.where(
                pull_ready,
                pull_command,
                -depth_delta,
            )
            desired_actions = torch.zeros(
                args.num_envs,
                6,
                device=environment.device,
            )
            desired_actions[:, :3] = _world_delta_action(
                state,
                local_delta,
            ).clamp(-1.0, 1.0)
            # The grasped terminal already starts inside the task yaw
            # tolerance in the nominal qualification.  Driving hand yaw while
            # the part is frictionally held can excite slip; the live guide
            # torque supplies contact-phase self-alignment instead.
            desired_actions[:, 5] = 0.0
            pull_actions = _track_filtered_action(
                desired_actions,
                state.actions,
                state.ema_factor,
            )
            # The insertion phase intentionally benefits from the configured
            # smoothing tail to push through the snap force.  Cancel that tail
            # only when a seated world transitions to closed-loop retention.
            actions = torch.where(
                pull_ready.unsqueeze(-1),
                pull_actions,
                desired_actions,
            )
            if probe_failure_step is not None:
                zero_desired = torch.zeros_like(desired_actions[probe_world])
                actions[probe_world] = _track_filtered_action(
                    zero_desired,
                    state.actions[probe_world],
                    state.ema_factor,
                )
            observations, rewards, terminated, truncated, _ = environment.step(actions)
            if not all(
                bool(torch.isfinite(value).all()) for value in observations.values()
            ):
                raise AssertionError("non-finite snap-fit observation")
            if not bool(torch.isfinite(rewards).all()):
                raise AssertionError("non-finite snap-fit reward")
            if bool(terminated.any() | truncated.any()):
                raise AssertionError("snap-fit scripted smoke ended early")
            state.prepare_post_step()
            peak_wrist_force = torch.maximum(
                peak_wrist_force,
                torch.linalg.vector_norm(
                    state.processed_wrist_wrench[:, :3],
                    dim=-1,
                ),
            )
            current_success = state.strict_success()
            ever_success |= current_success
            qualification_streak = _update_qualification_streak(
                qualification_streak,
                current_success,
            )
            if args.overforce_probe:
                peak_probe_measured_force = max(
                    peak_probe_measured_force,
                    float(state.measured_axial_force_n()[probe_world]),
                )
                peak_probe_overforce_dwell = max(
                    peak_probe_overforce_dwell,
                    int(state.retention_overforce_dwell[probe_world]),
                )
                probe_failed = bool(
                    state.damaged[probe_world] & state.released[probe_world]
                )
                if probe_failure_step is None and probe_failed:
                    probe_failure_step = step + 1
                elif probe_failure_step is not None:
                    probe_sticky_verified = (
                        probe_failed
                        and not bool(state.latch_engaged[probe_world].any())
                        and not bool(current_success[probe_world])
                    )
                    break
            elif bool((qualification_streak >= _TERMINAL_HOLD_STEPS).all()):
                break

        diagnostics = state.task_diagnostics()
        current_success = state.strict_success()
        final_depth = diagnostics["snap_fit_depth_m"]
        final_xy = diagnostics["snap_fit_xy_error_m"]
        final_yaw = diagnostics["snap_fit_yaw_error_rad"]
        contact = state.data.contact
        contact_geom = contact.geom.detach().cpu()
        contact_world = contact.worldid.detach().cpu()
        contact_type = contact.type.detach().cpu()
        contact_pairs: list[list[str]] = []
        active_contacts = int(state.data.nacon[0])
        for index, (pair, world, kind) in enumerate(
            zip(
                contact_geom,
                contact_world,
                contact_type,
                strict=True,
            )
        ):
            if (
                index >= active_contacts
                or int(world) != 0
                or int(kind) <= 0
                or int(pair[0]) < 0
            ):
                continue
            names = [
                state.model.geom(int(pair[0])).name,
                state.model.geom(int(pair[1])).name,
            ]
            if names not in contact_pairs:
                contact_pairs.append(names)
        result = {
            "task_id": str(config["environment"]["task_id"]),
            "asset_id": state.asset_id,
            "seed": args.seed,
            "num_envs": args.num_envs,
            "steps": step + 1,
            "strict_successes": int(torch.count_nonzero(current_success)),
            "strict_success_rate": float(current_success.float().mean()),
            "ever_strict_successes": int(torch.count_nonzero(ever_success)),
            "terminal_hold_steps": int(qualification_streak.min()),
            "retention_deflection_range_m": [
                float(retention_command.min()),
                float(retention_command.max()),
            ],
            "actor_shape": list(observations["actor"].shape),
            "critic_shape": list(observations["critic"].shape),
            "peak_modeled_force_n": float(diagnostics["snap_fit_peak_force_n"].max()),
            "peak_wrist_force_n": float(peak_wrist_force.max()),
            "final_wrist_force_range_n": [
                float(
                    torch.linalg.vector_norm(
                        state.processed_wrist_wrench[:, :3], dim=-1
                    ).min()
                ),
                float(
                    torch.linalg.vector_norm(
                        state.processed_wrist_wrench[:, :3], dim=-1
                    ).max()
                ),
            ],
            "final_measured_axial_force_range_n": [
                float(state.measured_axial_force_n().min()),
                float(state.measured_axial_force_n().max()),
            ],
            "final_modeled_retention_force_range_n": [
                float(diagnostics["snap_fit_retention_force_n"].min()),
                float(diagnostics["snap_fit_retention_force_n"].max()),
            ],
            "force_drop_all": bool(
                diagnostics["snap_fit_force_drop_detected"].bool().all()
            ),
            "measured_force_drop_all": bool(
                diagnostics["snap_fit_measured_force_drop_detected"].bool().all()
            ),
            "seat_reached_all": bool(diagnostics["snap_fit_seat_reached"].bool().all()),
            "retention_complete_all": bool(
                diagnostics["snap_fit_retention_dwell_fraction"].eq(1.0).all()
            ),
            "damaged_count": int(torch.count_nonzero(diagnostics["snap_fit_damaged"])),
            "released_count": int(
                torch.count_nonzero(diagnostics["snap_fit_released"])
            ),
            "left_latched_count": int(
                torch.count_nonzero(diagnostics["snap_fit_left_latched"])
            ),
            "right_latched_count": int(
                torch.count_nonzero(diagnostics["snap_fit_right_latched"])
            ),
            "depth_range_m": [float(final_depth.min()), float(final_depth.max())],
            "maximum_depth_range_m": [
                float(state.maximum_tip_depth_m.min()),
                float(state.maximum_tip_depth_m.max()),
            ],
            "xy_error_range_m": [float(final_xy.min()), float(final_xy.max())],
            "yaw_error_range_rad": [float(final_yaw.min()), float(final_yaw.max())],
            "break_depth_range_m": [
                float(state.latch_break_depth_m.min()),
                float(state.latch_break_depth_m.max()),
            ],
            "retention_dwell_range": [
                int(state.retention_dwell.min()),
                int(state.retention_dwell.max()),
            ],
            "peg_tilt_range_deg": [
                float(state.peg_tilt_deg().min()),
                float(state.peg_tilt_deg().max()),
            ],
            "pinch_to_grasp_range_m": [
                float(state.pinch_to_grasp_distance().min()),
                float(state.pinch_to_grasp_distance().max()),
            ],
            "pinch_target_error_range_m": [
                float(
                    torch.linalg.vector_norm(
                        state.target_pos - state.data.site_xpos[:, state.pinch_site_id],
                        dim=-1,
                    ).min()
                ),
                float(
                    torch.linalg.vector_norm(
                        state.target_pos - state.data.site_xpos[:, state.pinch_site_id],
                        dim=-1,
                    ).max()
                ),
            ],
            "world_zero_contact_pairs": contact_pairs,
        }
        if args.overforce_probe:
            result["overforce_probe"] = {
                "world": probe_world,
                "retention_stiffness_n_per_m": float(
                    state.retention_stiffness_n_per_m[probe_world]
                ),
                "threshold_n": float(state.retention_overforce_threshold_n),
                "required_dwell_steps": int(state.retention_overforce_dwell_steps),
                "required_dwell_s": float(
                    state.retention_overforce_dwell_steps * environment.step_dt
                ),
                "observed_dwell_steps": peak_probe_overforce_dwell,
                "peak_measured_force_n": peak_probe_measured_force,
                "failure_step": probe_failure_step,
                "sticky_followup_steps": (
                    0 if probe_failure_step is None else step + 1 - probe_failure_step
                ),
                "sticky_verified": probe_sticky_verified,
                "seat_reached": bool(state.seat_reached[probe_world]),
                "damaged": bool(state.damaged[probe_world]),
                "released": bool(state.released[probe_world]),
                "both_latched": bool(state.latch_engaged[probe_world].all()),
                "strict_success": bool(current_success[probe_world]),
            }
        print(json.dumps(result, indent=2, sort_keys=True))
        if args.overforce_probe:
            probe = result["overforce_probe"]
            probe_passed = (
                probe["peak_measured_force_n"] > probe["threshold_n"]
                and probe["observed_dwell_steps"] >= probe["required_dwell_steps"]
                and probe["seat_reached"]
                and probe["damaged"]
                and probe["released"]
                and probe["sticky_followup_steps"] >= 1
                and probe["sticky_verified"]
                and not probe["both_latched"]
                and not probe["strict_success"]
            )
            if not probe_passed:
                raise AssertionError(f"scripted overforce probe failed: {result}")
        elif not bool(
            current_success.all() & (qualification_streak >= _TERMINAL_HOLD_STEPS).all()
        ):
            raise AssertionError(f"scripted snap-fit qualification failed: {result}")
    finally:
        environment.close()


if __name__ == "__main__":
    main()
