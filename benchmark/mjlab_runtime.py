"""Native MJLab runtime used by benchmark collection and IL evaluation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation as R

from benchmark.config import (
    apply_asset_grasp_planning_calibration,
    resolve_grasp_planning_config,
)
from benchmark.grasp_planning import DemonstrationPhase
from benchmark.grasp_planning import HandoffTarget
from benchmark.grasp_planning import PlannedStep
from benchmark.grasp_planning import PlanningFailure
from benchmark.grasp_planning import lift_transfer_waypoints
from envs.tasks.insertion.contract import INSERTION_CONTRACT_V2
from envs.tasks.insertion.cpu_contract import SingleArmInsertRolloutSnapshot


_CAMERA_ALIASES = {"front": "front", "wrist": "handcam_rgb"}


def _wrap_angle(value: float) -> float:
    return float((value + np.pi) % (2.0 * np.pi) - np.pi)


def _minimum_jerk(value: np.ndarray) -> np.ndarray:
    return 10.0 * value**3 - 15.0 * value**4 + 6.0 * value**5


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return np.asarray(value)


def _snap_fit_metric_overrides(
    *,
    task_parameters: Mapping[str, Any],
    diagnostics: Mapping[str, float | bool],
    seat_depth_m: float,
    phase_success: bool,
) -> dict[str, Any]:
    """Build force-aware canonical metrics from snap-fit diagnostics.

    This helper is simulator-independent so the benchmark contract can be
    regression-tested without importing MJLab or requiring a GPU.
    """

    depth = float(diagnostics["snap_fit_depth_m"])
    xy_error = float(diagnostics["snap_fit_xy_error_m"])
    yaw_error_rad = abs(float(diagnostics["snap_fit_yaw_error_rad"]))
    modeled_axial_force = abs(float(diagnostics["snap_fit_axial_force_n"]))
    signed_measured_axial_force = float(
        diagnostics["snap_fit_signed_measured_axial_force_n"]
    )
    axial_force = abs(signed_measured_axial_force)
    measured_compressive_force = float(
        diagnostics["snap_fit_compressive_measured_force_n"]
    )
    measured_retention_force = max(signed_measured_axial_force, 0.0)
    lateral_force = abs(float(diagnostics["snap_fit_lateral_force_n"]))
    modeled_retention_force = abs(float(diagnostics["snap_fit_retention_force_n"]))
    retention_force = measured_retention_force
    retention_fraction = float(
        np.clip(
            diagnostics["snap_fit_retention_dwell_fraction"],
            0.0,
            1.0,
        )
    )
    snap_loading_peak_force = max(
        float(diagnostics["snap_fit_snap_loading_peak_force_n"]),
        0.0,
    )
    global_measured_peak_force = abs(
        float(diagnostics["snap_fit_measured_peak_force_n"])
    )
    left_latched = bool(diagnostics["snap_fit_left_latched"])
    right_latched = bool(diagnostics["snap_fit_right_latched"])
    analytical_force_drop_detected = bool(diagnostics["snap_fit_force_drop_detected"])
    measured_force_drop_detected = bool(
        diagnostics["snap_fit_measured_force_drop_detected"]
    )
    force_drop_detected = bool(
        analytical_force_drop_detected and measured_force_drop_detected
    )
    seat_reached = bool(diagnostics["snap_fit_seat_reached"])
    damaged = bool(diagnostics["snap_fit_damaged"])
    success_latch = bool(diagnostics["snap_fit_success_latch"])

    success_xy = float(task_parameters["success_xy_m"])
    success_yaw_rad = np.deg2rad(float(task_parameters["success_yaw_deg"]))
    retention_release = float(task_parameters["retention_release_distance_m"])
    retained_depth = max(float(seat_depth_m) - retention_release, 0.0)
    force_low, force_high = (
        float(value) for value in task_parameters["force_target_band_n"]
    )
    retention_low, retention_high = (
        float(value) for value in task_parameters["retention_force_band_n"]
    )

    xy_aligned = xy_error <= success_xy
    yaw_aligned = yaw_error_rad <= success_yaw_rad
    depth_reached = depth >= retained_depth
    both_latched = left_latched and right_latched
    force_target_met = force_low <= measured_compressive_force <= force_high
    force_peak_reached = snap_loading_peak_force >= force_low
    measured_retention_force_in_band = (
        retention_low <= retention_force <= retention_high
    )
    modeled_retention_force_in_band = (
        retention_low <= modeled_retention_force <= retention_high
    )
    retention_force_in_band = bool(
        measured_retention_force_in_band and modeled_retention_force_in_band
    )
    retention_test_complete = retention_fraction >= 1.0
    undamaged = not damaged
    geometry_valid = bool(xy_aligned and yaw_aligned and depth_reached)
    snap_fit_complete = bool(
        geometry_valid
        and seat_reached
        and both_latched
        and force_peak_reached
        and force_drop_detected
        and retention_force_in_band
        and retention_test_complete
        and success_latch
        and undamaged
    )
    insertion_scale = max(float(seat_depth_m), 1.0e-12)
    return {
        "alignment_error_m": xy_error,
        "remaining_depth_m": float(seat_depth_m) - depth,
        "insertion_progress_fraction": float(
            np.clip(depth / insertion_scale, 0.0, 1.0)
        ),
        "yaw_error_deg": float(np.rad2deg(yaw_error_rad)),
        "axial_force_n": axial_force,
        "axial_force_signed_n": signed_measured_axial_force,
        "measured_axial_force_signed_n": signed_measured_axial_force,
        "measured_compressive_force_n": measured_compressive_force,
        "modeled_axial_force_n": modeled_axial_force,
        "lateral_force_n": lateral_force,
        "insertion_depth_m": depth,
        "peak_force_n": snap_loading_peak_force,
        "snap_loading_peak_force_n": snap_loading_peak_force,
        "global_measured_peak_force_n": global_measured_peak_force,
        "retention_force_n": retention_force,
        "measured_retention_force_n": measured_retention_force,
        "modeled_retention_force_n": modeled_retention_force,
        "measured_retention_force_in_band": (measured_retention_force_in_band),
        "modeled_retention_force_in_band": (modeled_retention_force_in_band),
        "retention_dwell_fraction": retention_fraction,
        "left_latched": left_latched,
        "right_latched": right_latched,
        "force_drop_detected": force_drop_detected,
        "analytical_force_drop_detected": analytical_force_drop_detected,
        "measured_force_drop_detected": measured_force_drop_detected,
        "seat_reached": seat_reached,
        "damaged": damaged,
        "conditions": {
            "xy_aligned": xy_aligned,
            "depth_reached": depth_reached,
            "phase_aligned": bool(phase_success and yaw_aligned),
            "task_geometry_valid": geometry_valid,
            "seat_reached": seat_reached,
            "left_latched": left_latched,
            "right_latched": right_latched,
            "both_latched": both_latched,
            "force_target_met": force_target_met,
            "force_peak_reached": force_peak_reached,
            "force_drop_detected": force_drop_detected,
            "measured_retention_force_in_band": (measured_retention_force_in_band),
            "modeled_retention_force_in_band": (modeled_retention_force_in_band),
            "retention_force_in_band": retention_force_in_band,
            "retention_test_complete": retention_test_complete,
            "undamaged": undamaged,
            "yaw_aligned": yaw_aligned,
            "snap_fit_complete": snap_fit_complete,
        },
    }


def _resolve_camera_name(environment: Any, key: str) -> str:
    requested = _CAMERA_ALIASES.get(key, key)
    model = environment.sim.mj_model
    available = [model.camera(index).name for index in range(model.ncam)]
    if requested in available:
        return requested
    matches = [
        name
        for name in available
        if name is not None and name.rsplit("/", 1)[-1] == requested
    ]
    if len(matches) == 1:
        return str(matches[0])
    raise KeyError(
        f"MJLab model has no camera for {key!r} ({requested!r}); available={available}"
    )


def _policy_observation_slices(state: Any) -> dict[str, tuple[int, int]]:
    fields: list[tuple[str, int]] = [
        ("fingertip_position", 3),
        ("fingertip_orientation", 4),
        ("relative_yaw_phase", 2),
    ]
    fields.extend((("linear_velocity", 3), ("angular_velocity", 3)))
    if bool(state.cfg["wrist_wrench"]["actor_observation_enabled"]):
        fields.append(("wrist_wrench", 6))
    fields.append(("previous_action", 6))
    result: dict[str, tuple[int, int]] = {}
    start = 0
    for name, size in fields:
        result[name] = (start, start + size)
        start += size
    return result


class MjlabBenchmarkEnvironment:
    """Expose one native GPU world through the benchmark environment contract."""

    def __init__(
        self,
        environment: Any,
        *,
        camera_keys: Sequence[str],
    ) -> None:
        import gymnasium as gym
        import torch

        self.environment = environment
        self.state = environment.forcebench_state
        self.device = torch.device(environment.device)
        self.camera_keys = tuple(str(value) for value in camera_keys)
        self._camera_names = {
            key: _resolve_camera_name(environment, key) for key in self.camera_keys
        }
        self.metadata = {"render_fps": max(1, round(1.0 / float(environment.step_dt)))}
        self.action_space = gym.spaces.Box(
            -1.0, 1.0, shape=(INSERTION_CONTRACT_V2.action_dim,), dtype=np.float32
        )
        actor_dim = int(self.state.actor_observation().shape[-1])
        critic_dim = int(self.state.critic_observation().shape[-1])
        self.observation_space = gym.spaces.Dict(
            {
                "policy": gym.spaces.Box(
                    -np.inf, np.inf, shape=(actor_dim,), dtype=np.float32
                ),
                "critic": gym.spaces.Box(
                    -np.inf, np.inf, shape=(critic_dim,), dtype=np.float32
                ),
            }
        )

    @property
    def env_step(self) -> int:
        return int(self.environment.episode_length_buf[0].item())

    @property
    def control_dt(self) -> float:
        return float(self.environment.step_dt)

    def seed(self, seed: int) -> None:
        self.environment.seed(int(seed))

    def _observation(self) -> dict[str, np.ndarray]:
        return {
            "policy": _to_numpy(self.state.actor_observation()[0]).astype(
                np.float32, copy=True
            ),
            "critic": _to_numpy(self.state.critic_observation()[0]).astype(
                np.float32, copy=True
            ),
        }

    def reset(self, *, seed: int | None = None) -> tuple[dict[str, np.ndarray], dict]:
        if seed is not None:
            self.seed(seed)
        self.environment.reset()
        return self._observation(), {}

    def step_imitation_action(
        self, action: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        import torch

        value = np.asarray(action, dtype=np.float32)
        if value.shape not in {(6,), (7,)}:
            raise ValueError(f"Expected a 6D or 7D IL action, got {value.shape}")
        if not np.isfinite(value).all():
            raise ValueError("IL action contains NaN or Inf")
        if value.shape == (7,):
            width = float(value[6])
            if not 0.0 <= width <= INSERTION_CONTRACT_V2.gripper_home_width:
                raise ValueError("IL gripper width must be in [0.0, 0.08]")
            self.state.gripper_hold_width = width
            value = value[:6]
        action_tensor = torch.as_tensor(
            value[None, :], device=self.device, dtype=torch.float32
        )
        observation, reward, terminated, truncated, extras = (
            self.environment.step_imitation_action(action_tensor)
        )
        del observation
        return (
            self._observation(),
            float(reward[0].item()),
            bool(terminated[0].item()),
            bool(truncated[0].item()),
            self._info(extras, terminated=terminated, truncated=truncated),
        )

    def _info(
        self,
        extras: Mapping[str, Any],
        *,
        terminated: Any,
        truncated: Any,
    ) -> dict[str, Any]:
        import torch

        success = bool(self.state.success()[0].item())
        strict_success = bool(self.state.strict_success()[0].item())
        task_geometry_success = bool(self.state.geometry_success()[0].item())
        phase_success = bool(self.state.phase_success()[0].item())
        if self.state.connector_diagnostics_applicable:
            from envs.rl.mjlab.state import (
                CONNECTOR_STRICT_PENETRATION_THRESHOLD_M,
            )

            task_geometry_success = bool(
                task_geometry_success
                and self.state.peg_socket_penetration_m()[0].item()
                <= CONNECTOR_STRICT_PENETRATION_THRESHOLD_M
            )
        invalid = bool(self.state.invalid_physics()[0].item())
        root_xy, root_z = self.state.root_to_socket_metrics()
        tip_xy, tip_z = self.state.tip_to_socket_metrics()
        info = {
            "task_id": str(self.state.cfg["task_id"]),
            "asset_id": self.state.asset_id,
            "is_success": success,
            "succeed": success,
            "position_success": bool(self.state.geometry_success()[0].item()),
            "task_geometry_success": task_geometry_success,
            "phase_success": phase_success,
            "strict_success": strict_success,
            "invalid_physics": invalid,
            "TimeLimit.truncated": bool(truncated[0].item()),
            "terminated": bool(terminated[0].item()),
            "root_to_socket_xy": float(root_xy[0].item()),
            "root_to_socket_z": float(root_z[0].item()),
            "tip_to_socket_xy": float(tip_xy[0].item()),
            "tip_to_socket_z": float(tip_z[0].item()),
            "peg_tilt_deg": float(self.state.peg_tilt_deg()[0].item()),
            "yaw_error_deg": float(
                np.rad2deg(self.state.symmetry_yaw_error_rad()[0].item())
            ),
            "wrist_force_norm": float(
                self.state.processed_wrist_wrench[0, :3].norm().item()
            ),
            "wrist_torque_norm": float(
                self.state.processed_wrist_wrench[0, 3:].norm().item()
            ),
        }
        info.update(
            {
                key: (
                    bool(value[0].item())
                    if value.dtype == torch.bool
                    else float(value[0].item())
                )
                for key, value in self.state.task_diagnostics().items()
            }
        )
        info["benchmark_metrics"] = self._benchmark_metrics(
            task_geometry_success=task_geometry_success,
            phase_success=phase_success,
        )
        return info

    def _benchmark_metrics(
        self,
        *,
        task_geometry_success: bool,
        phase_success: bool,
    ) -> dict[str, Any]:
        state = self.state
        index = 0
        root_xy, root_z = state.root_to_socket_metrics()
        alignment_error = float(root_xy[index].item())
        remaining_depth = float(root_z[index].item())
        insertion_depth = max(float(state.insertion_depth_m), 1.0e-12)
        progress = float(np.clip(1.0 - remaining_depth / insertion_depth, 0.0, 1.0))
        reward_cfg = state.cfg["reward"]["tacinsert"]
        xy_threshold = (
            float(reward_cfg["milestone_xy_threshold_m"])
            if bool(reward_cfg["enabled"])
            else float(INSERTION_CONTRACT_V2.success_xy_threshold)
        )
        success_fraction = (
            float(reward_cfg["success_fraction"])
            if bool(reward_cfg["enabled"])
            else float(INSERTION_CONTRACT_V2.success_height_fraction)
        )
        xy_aligned = alignment_error < xy_threshold
        depth_reached = remaining_depth < insertion_depth * success_fraction
        extra_conditions: dict[str, bool] = {}
        extra_metrics: dict[str, Any] = {}
        task_id = str(state.cfg["task_id"])
        diagnostics = state.task_diagnostics()
        if task_id == "charger_insert":
            parameters = state.task_parameters
            left_depth = float(diagnostics["left_depth_m"][index].item())
            right_depth = float(diagnostics["right_depth_m"][index].item())
            min_depth = min(left_depth, right_depth)
            alignment_error = float(diagnostics["max_tip_xy_error_m"][index].item())
            target_depth = float(parameters["success_depth_m"])
            remaining_depth = target_depth - min_depth
            progress = float(
                np.clip(
                    min_depth / max(target_depth, 1.0e-12),
                    0.0,
                    1.0,
                )
            )
            xy_aligned = alignment_error <= float(parameters["success_xy_m"])
            depth_reached = min_depth >= target_depth
        elif task_id == "gear_insert":
            parameters = state.task_parameters
            xy_aligned = alignment_error < xy_threshold
            depth_reached = bool(
                -float(parameters["bottom_overtravel_m"])
                <= remaining_depth
                < float(parameters["success_bottom_error_m"])
            )
        elif task_id == "gear_assembly":
            parameters = state.task_parameters
            depth_reached = remaining_depth < float(
                parameters["success_bottom_error_m"]
            )
            extra_conditions = {
                "not_overtravelled": bool(
                    remaining_depth >= -float(parameters["bottom_overtravel_m"])
                ),
                "tilt_aligned": bool(
                    state.peg_tilt_deg()[index].item()
                    <= float(parameters["success_tilt_deg"])
                ),
            }
        elif task_id == "snap_fit_insert":
            scalar_diagnostics = {
                key: value[index].item() for key, value in diagnostics.items()
            }
            seat_depth = float(state.seat_depth_m[index].item())
            snap_metrics = _snap_fit_metric_overrides(
                task_parameters=state.task_parameters,
                diagnostics=scalar_diagnostics,
                seat_depth_m=seat_depth,
                phase_success=phase_success,
            )
            alignment_error = float(snap_metrics["alignment_error_m"])
            remaining_depth = float(snap_metrics["remaining_depth_m"])
            progress = float(snap_metrics["insertion_progress_fraction"])
            xy_aligned = bool(snap_metrics["conditions"]["xy_aligned"])
            depth_reached = bool(snap_metrics["conditions"]["depth_reached"])
            extra_conditions = dict(snap_metrics.pop("conditions"))
            extra_metrics = snap_metrics
        yaw_error_deg = (
            None
            if state.asset is None or state.asset.yaw_symmetry_order == 0
            else float(np.rad2deg(state.symmetry_yaw_error_rad()[index].item()))
        )
        return {
            "wrist_force_n": float(
                state.processed_wrist_wrench[index, :3].norm().item()
            ),
            "wrist_torque_nm": float(
                state.processed_wrist_wrench[index, 3:].norm().item()
            ),
            "alignment_error_m": alignment_error,
            "remaining_depth_m": remaining_depth,
            "insertion_progress_fraction": progress,
            "yaw_error_deg": yaw_error_deg,
            **extra_metrics,
            "conditions": {
                "xy_aligned": bool(xy_aligned),
                "depth_reached": bool(depth_reached),
                "phase_aligned": bool(phase_success),
                "task_geometry_valid": bool(task_geometry_success),
                **extra_conditions,
            },
        }

    def raw_observation(self) -> dict[str, np.ndarray]:
        return self._observation()

    def render(self) -> list[np.ndarray]:
        return [
            np.asarray(
                self.environment.render_camera(self._camera_names[key]),
                dtype=np.uint8,
            ).copy()
            for key in self.camera_keys
        ]

    def rollout_snapshot(self) -> SingleArmInsertRolloutSnapshot:
        from mjlab.utils.lab_api.math import quat_from_matrix
        from envs.tasks import get_task_spec

        state = self.state
        index = 0
        model = state.model
        data = state.data
        eef_quat = quat_from_matrix(
            data.site_xmat[index, state.pinch_site_id][None, ...]
        )[0]
        camera_positions: dict[str, np.ndarray] = {}
        camera_rotmats: dict[str, np.ndarray] = {}
        camera_fovy: dict[str, float] = {}
        for key, name in self._camera_names.items():
            camera_id = int(model.camera(name).id)
            camera_positions[key] = _to_numpy(data.cam_xpos[index, camera_id]).astype(
                np.float32, copy=True
            )
            camera_rotmats[key] = (
                _to_numpy(data.cam_xmat[index, camera_id])
                .reshape(9)
                .astype(np.float32, copy=True)
            )
            camera_fovy[key] = float(model.cam_fovy[camera_id])
        fixed_true = state.fixed_pos_obs_frame[index]
        fixed_observed = fixed_true + state.fixed_pos_obs_noise[index]
        task_id = str(state.cfg["task_id"])
        return SingleArmInsertRolloutSnapshot(
            task_id=task_id,
            task_variant=str(get_task_spec(task_id).task_variant),
            asset_id=None if state.asset_id is None else str(state.asset_id),
            control_dt=self.control_dt,
            render_fps=max(1, round(1.0 / self.control_dt)),
            policy_observation_slices=_policy_observation_slices(state),
            effective_action_indices=INSERTION_CONTRACT_V2.effective_action_indices,
            action_ema_factor=float(state.ema_factor),
            action_ema_enabled=True,
            applied_action=_to_numpy(state.actions[index]).astype(
                np.float32, copy=True
            ),
            previous_applied_action=_to_numpy(state.prev_actions[index]).astype(
                np.float32, copy=True
            ),
            joint_pos=_to_numpy(data.qpos[index, state.arm_qpos_ids]).astype(
                np.float32, copy=True
            ),
            joint_vel=_to_numpy(data.qvel[index, state.arm_dof_ids]).astype(
                np.float32, copy=True
            ),
            eef_pos=_to_numpy(data.site_xpos[index, state.pinch_site_id]).astype(
                np.float32, copy=True
            ),
            eef_quat_wxyz=_to_numpy(eef_quat).astype(np.float32, copy=True),
            eef_linvel=_to_numpy(state.ee_linvel[index]).astype(np.float32, copy=True),
            eef_angvel=_to_numpy(state.ee_angvel[index]).astype(np.float32, copy=True),
            wrist_wrench_raw=_to_numpy(state.raw_wrist_wrench()[index]).astype(
                np.float32, copy=True
            ),
            wrist_wrench_processed=_to_numpy(
                state.processed_wrist_wrench[index]
            ).astype(np.float32, copy=True),
            wrist_wrench_tare=_to_numpy(state.wrist_wrench_tare[index]).astype(
                np.float32, copy=True
            ),
            gripper_width=np.asarray(
                [
                    float(
                        data.qpos[index, state.finger_qpos_ids[0]]
                        + data.qpos[index, state.finger_qpos_ids[1]]
                    )
                ],
                dtype=np.float32,
            ),
            held_pose_wxyz=np.concatenate(
                (
                    _to_numpy(data.xpos[index, state.peg_body_id]),
                    _to_numpy(data.xquat[index, state.peg_body_id]),
                )
            ).astype(np.float32, copy=False),
            fixed_pose_wxyz=np.concatenate(
                (
                    _to_numpy(data.xpos[index, state.socket_body_id]),
                    _to_numpy(data.xquat[index, state.socket_body_id]),
                )
            ).astype(np.float32, copy=False),
            fixed_position_true=_to_numpy(fixed_true).astype(np.float32, copy=True),
            fixed_position_observed=_to_numpy(fixed_observed).astype(
                np.float32, copy=True
            ),
            table_delta_height=np.asarray(
                [float(state.delta_h[index].item())], dtype=np.float32
            ),
            camera_positions=camera_positions,
            camera_rotmats=camera_rotmats,
            camera_fovy_degrees=camera_fovy,
        )

    def close(self) -> None:
        self.environment.close()


def make_mjlab_benchmark_environment(
    task_config: Mapping[str, Any],
    *,
    seed: int,
    device: str,
    camera_keys: Sequence[str],
    include_grasp_fixture: bool = False,
) -> MjlabBenchmarkEnvironment:
    import torch
    from mjlab.utils.torch import configure_torch_backends

    from envs.rl.mjlab.env import ForceBenchManagerBasedRlEnv
    from envs.rl.mjlab.env import make_single_arm_insert_env_cfg

    torch_device = torch.device(device)
    if torch_device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Native MJLab benchmark execution requires CUDA")
    torch.cuda.set_device(torch_device)
    configure_torch_backends()
    env_cfg = make_single_arm_insert_env_cfg(
        task_config,
        num_envs=1,
        seed=int(seed),
        include_grasp_fixture=include_grasp_fixture,
    )
    env_cfg.auto_reset = False
    env_cfg.viewer.width = 640
    env_cfg.viewer.height = 640
    env_cfg.viewer.env_idx = 0
    env_cfg.viewer.max_extra_envs = 0
    environment = ForceBenchManagerBasedRlEnv(
        cfg=env_cfg,
        device=str(torch_device),
        render_mode="rgb_array",
    )
    return MjlabBenchmarkEnvironment(environment, camera_keys=camera_keys)


class MjlabCollectionVecAdapter:
    """SB3-shaped view of one native MJLab world for the shared collector."""

    def __init__(self, raw_env: MjlabBenchmarkEnvironment, checkpoint: Path, config):
        import torch
        from mjlab.rl import RslRlVecEnvWrapper

        from envs.rl.mjlab.inference import MjlabInferencePolicy

        self.raw_env = raw_env
        self.environment = raw_env.environment
        self.wrapper = RslRlVecEnvWrapper(self.environment, clip_actions=1.0)
        self.policy = MjlabInferencePolicy(
            env=self.wrapper,
            config=config,
            device=str(raw_env.device),
            checkpoint_path=checkpoint,
        )
        self.device = raw_env.device
        self.action_space = raw_env.action_space
        self.observation_space = raw_env.observation_space
        self.training = False
        self.norm_reward = False
        self._original: dict[str, np.ndarray] | None = None
        self._normalized_tensor = None
        self._torch = torch

    @staticmethod
    def _mapping(observation: Any) -> dict[str, np.ndarray]:
        return {
            "policy": _to_numpy(observation["actor"]).astype(np.float32, copy=True),
            "critic": _to_numpy(observation["critic"]).astype(np.float32, copy=True),
        }

    def seed(self, seed: int) -> None:
        self.raw_env.seed(seed)

    def _set_observation(self, observation: Any) -> dict[str, np.ndarray]:
        self._original = self._mapping(observation)
        self._normalized_tensor = self.policy.runner.env.normalize_observations(
            observation
        )
        return self._mapping(self._normalized_tensor)

    def reset(self) -> dict[str, np.ndarray]:
        observation, _ = self.wrapper.reset()
        return self._set_observation(observation)

    def normalize_obs(
        self, observation: Mapping[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        from tensordict import TensorDict

        actor = self._torch.as_tensor(
            observation["policy"], device=self.device, dtype=self._torch.float32
        )
        critic = self._torch.as_tensor(
            observation["critic"], device=self.device, dtype=self._torch.float32
        )
        tensor = TensorDict(
            {"actor": actor, "critic": critic},
            batch_size=[int(actor.shape[0])],
            device=self.device,
        )
        self._original = {
            key: np.asarray(value).copy() for key, value in observation.items()
        }
        self._normalized_tensor = self.policy.runner.env.normalize_observations(tensor)
        return self._mapping(self._normalized_tensor)

    def step(
        self, actions: np.ndarray
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, list[dict[str, Any]]]:
        action = self._torch.as_tensor(
            actions, device=self.device, dtype=self._torch.float32
        )
        observation, rewards, dones, extras = self.wrapper.step(action)
        normalized = self._set_observation(observation)
        terminated = self.environment.reset_terminated
        truncated = self.environment.reset_time_outs
        info = self.raw_env._info(extras, terminated=terminated, truncated=truncated)
        return (
            normalized,
            _to_numpy(rewards).astype(np.float32, copy=True),
            _to_numpy(dones).astype(bool, copy=True),
            [info],
        )

    def get_original_obs(self) -> dict[str, np.ndarray]:
        if self._original is None:
            raise RuntimeError("MJLab collection environment has not been reset")
        return {key: value.copy() for key, value in self._original.items()}


class MjlabCollectionPolicy:
    """SB3-like deterministic API backed by the original MJLab actor."""

    def __init__(self, vec: MjlabCollectionVecAdapter) -> None:
        self.vec = vec
        self.action_space = vec.action_space
        self.observation_space = vec.observation_space

    def predict(
        self,
        observation: Mapping[str, np.ndarray],
        *,
        state: Any = None,
        episode_start: np.ndarray | None = None,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, None]:
        del observation, state
        if not deterministic:
            raise ValueError("MJLab collection supports deterministic inference only")
        if self.vec._normalized_tensor is None:
            raise RuntimeError("MJLab collection has no active observation")
        with self.vec._torch.inference_mode():
            if episode_start is not None:
                reset = self.vec._torch.as_tensor(
                    episode_start,
                    device=self.vec.device,
                    dtype=self.vec._torch.bool,
                )
                if bool(self.vec._torch.any(reset)):
                    self.vec.policy.model.reset(reset)
            action = self.vec.policy.model(self.vec._normalized_tensor)
        return _to_numpy(action).astype(np.float32, copy=True), None


def make_mjlab_collection_runtime(
    *,
    checkpoint: Path,
    seed: int,
    device: str,
    camera_keys: Sequence[str],
    include_grasp_fixture: bool = False,
) -> tuple[MjlabCollectionVecAdapter, MjlabCollectionPolicy, MjlabBenchmarkEnvironment]:
    from envs.rl.mjlab.config import load_run_config
    from envs.rl.mjlab.config import task_config
    from envs.rl.mjlab.layout import run_dir_from_checkpoint

    source_config = load_run_config(run_dir_from_checkpoint(checkpoint))
    raw_env = make_mjlab_benchmark_environment(
        task_config(source_config),
        seed=seed,
        device=device,
        camera_keys=camera_keys,
        include_grasp_fixture=include_grasp_fixture,
    )
    vec = MjlabCollectionVecAdapter(raw_env, checkpoint, source_config)
    return vec, MjlabCollectionPolicy(vec), raw_env


class MjlabGraspThenInsertAdapter:
    """Native-GPU table grasp and handoff planner for one MJLab world."""

    _SAFETY_FIELDS = (
        "invalid_qacc_threshold",
        "invalid_finger_peg_penetration",
        "invalid_peg_socket_penetration",
        "invalid_peg_tilt_deg",
        "invalid_pinch_to_grasp",
    )

    def __init__(
        self, env: MjlabBenchmarkEnvironment, config: Mapping[str, Any]
    ) -> None:
        self.env = env
        self.state = env.state
        self.environment = env.environment
        self.config = resolve_grasp_planning_config(dict(config))
        self.config = apply_asset_grasp_planning_calibration(
            self.config,
            self.state.task_parameters,
        )
        self.target: HandoffTarget | None = None
        self._saved: dict[str, Any] = {}
        self._table_top = 0.0
        self._grasp_position = np.zeros(3, dtype=np.float64)
        self._grasp_yaw = 0.0
        self._phase_ready_streak: dict[DemonstrationPhase, int] = {}
        self._fixture = (
            self.state.asset.grasp_fixture if self.state.asset is not None else None
        )
        self._fixture_body_id: int | None = None
        self._fixture_mocap_id: int | None = None
        if self._fixture is not None:
            import mujoco

            try:
                self._fixture_body_id = self.state._id(
                    mujoco.mjtObj.mjOBJ_BODY, self._fixture.body
                )
            except KeyError as error:
                raise ValueError(
                    "grasp_then_insert asset declares a grasp fixture, but the "
                    "MJLab environment was built without it"
                ) from error
            self._fixture_mocap_id = int(
                self.state.model.body_mocapid[self._fixture_body_id]
            )
            if self._fixture_mocap_id < 0:
                raise ValueError("MJLab grasp fixture body must be a mocap body")
        self._build_contact_masks()

    def _build_contact_masks(self) -> None:
        import mujoco
        import torch

        model = self.state.model
        peg = self.state.peg_body_id
        left = self.state._id(mujoco.mjtObj.mjOBJ_BODY, "left_finger")
        right = self.state._id(mujoco.mjtObj.mjOBJ_BODY, "right_finger")
        table = self.state.table_body_id
        names = [model.body(index).name or "" for index in range(model.nbody)]
        robot = {
            index
            for index, name in enumerate(names)
            if name.rsplit("/", 1)[-1].startswith(("link", "panda_"))
            or name.rsplit("/", 1)[-1] in {"attachment", "left_finger", "right_finger"}
        }
        self._body_ids = {
            "peg": peg,
            "socket": self.state.socket_body_id,
            "left": left,
            "right": right,
            "table": table,
            "fixture": self._fixture_body_id,
            "robot": robot,
        }
        self._geom_body = torch.as_tensor(
            model.geom_bodyid, device=self.state.device, dtype=torch.long
        )

    def _capture_target(self) -> HandoffTarget:
        snapshot = self.env.rollout_snapshot()
        hand_position = np.asarray(snapshot.eef_pos, dtype=np.float64)
        peg_position = np.asarray(snapshot.held_pose_wxyz[:3], dtype=np.float64)
        sampled_hand_rotation = R.from_quat(snapshot.eef_quat_wxyz, scalar_first=True)
        relative_position = sampled_hand_rotation.inv().apply(
            peg_position - hand_position
        )
        hand_yaw = 0.0
        hand_rotation = R.from_euler("z", hand_yaw) * R.from_euler("x", np.pi)
        hand_quaternion = hand_rotation.as_quat(scalar_first=True)
        peg_rotation = R.identity()
        canonical_peg_position = hand_position + hand_rotation.apply(relative_position)
        return HandoffTarget(
            hand_position=hand_position.copy(),
            hand_quaternion_wxyz=hand_quaternion,
            hand_yaw=hand_yaw,
            peg_position=canonical_peg_position,
            peg_quaternion_wxyz=peg_rotation.as_quat(scalar_first=True),
            hand_to_peg_position=relative_position.copy(),
            hand_to_peg_rotation=hand_rotation.inv() * peg_rotation,
        )

    def _capture_runtime(self) -> None:
        import torch

        self._saved = {
            "rng_state": torch.cuda.get_rng_state(self.state.device),
            "episode_noise": {
                key: value.clone() for key, value in self.state.episode_noise.items()
            },
            "step_noise": {
                key: value.clone() for key, value in self.state.step_noise.items()
            },
            "fixed_noise": self.state.fixed_pos_obs_noise.clone(),
            "gripper_width": float(self.state.gripper_hold_width),
            "position_bounds": self.state.pos_action_bounds.clone(),
            "episode_length_s": float(self.environment.cfg.episode_length_s),
            "safety": {
                name: float(getattr(self.state, name)) for name in self._SAFETY_FIELDS
            },
        }

    def _table_surface_height(self) -> float:
        import mujoco

        model = self.state.model
        geom_id = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "task/table_visual")
        )
        if geom_id < 0:
            geom_id = int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_visual")
            )
        if geom_id < 0:
            raise KeyError("MJLab table_visual geom was not found")
        geom_type = int(model.geom_type[geom_id])
        half_height = float(model.geom_size[geom_id, 2]) if geom_type == 6 else 0.0
        return float(self.state.data.geom_xpos[0, geom_id, 2].item() + half_height)

    def _set_peg_pose(self, position: np.ndarray, quaternion: np.ndarray) -> None:
        import torch

        state = self.state
        state.data.qpos[0, state.peg_qpos_adr : state.peg_qpos_adr + 3] = (
            torch.as_tensor(position, device=state.device, dtype=torch.float32)
        )
        state.data.qpos[0, state.peg_qpos_adr + 3 : state.peg_qpos_adr + 7] = (
            torch.as_tensor(quaternion, device=state.device, dtype=torch.float32)
        )
        state.data.qvel[0, state.peg_qvel_adr : state.peg_qvel_adr + 6] = 0.0
        self.environment.sim.forward()

    def _stage(self, seed: int) -> tuple[np.ndarray, float]:
        import torch
        from envs.rl.mjlab.math import down_quat

        if self.target is None:
            raise RuntimeError("MJLab handoff target was not captured")
        rng = np.random.default_rng(np.random.SeedSequence((int(seed), 0x47524153)))
        anchor = np.asarray(self.config["table_anchor_xy"], dtype=np.float64)
        jitter = float(self.config["placement_xy_jitter_m"])
        xy = anchor + rng.uniform(-jitter, jitter, size=2)
        self._table_top = self._table_surface_height()
        if self._fixture_mocap_id is not None:
            state = self.state
            state.data.mocap_pos[0, self._fixture_mocap_id] = torch.as_tensor(
                [xy[0], xy[1], self._table_top],
                device=state.device,
                dtype=torch.float32,
            )
            state.data.mocap_quat[0, self._fixture_mocap_id] = torch.as_tensor(
                [1.0, 0.0, 0.0, 0.0],
                device=state.device,
                dtype=torch.float32,
            )
            self.environment.sim.forward()
        tip_local_z = float(self.state.model.site_pos[self.state.peg_tip_site_id, 2])
        peg_position = np.asarray(
            [
                xy[0],
                xy[1],
                self._table_top
                + float(self.config["placement_clearance_m"])
                - tip_local_z,
            ],
            dtype=np.float64,
        )
        peg_quaternion = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._set_peg_pose(peg_position, peg_quaternion)

        state = self.state
        env_ids = state.all_env_ids
        state.data.qpos[env_ids[:, None], state.arm_qpos_ids[None, :]] = state.home
        state.data.qvel[env_ids[:, None], state.arm_dof_ids[None, :]] = 0.0
        open_width = float(self.config["initial_gripper_width_m"])
        state.data.qpos[env_ids[:, None], state.finger_qpos_ids[None, :]] = (
            open_width * 0.5
        )
        self.environment.sim.forward()

        hand_rotation = R.from_euler("x", np.pi)
        nominal_peg_position = peg_position.copy()
        nominal_peg_position[:2] = anchor
        fixed_start = nominal_peg_position + np.asarray(
            self.state.peg_grasp_local.detach().cpu(), dtype=np.float64
        )
        fixed_start[2] += float(self.config["pregrasp_clearance_m"])
        target_pos = torch.as_tensor(
            fixed_start[None, :], device=state.device, dtype=torch.float32
        )
        target_quat = down_quat(
            torch.zeros(1, device=state.device, dtype=torch.float32)
        )
        state._ik(env_ids, target_pos, target_quat, iterations=250)
        actual = state.data.site_xpos[0, state.pinch_site_id]
        if float(torch.linalg.vector_norm(actual - target_pos[0]).item()) > 0.002:
            raise PlanningFailure("ik_failed", "MJLab table-start IK did not converge")
        state.current_yaw[:] = 0.0
        state.target_pos[:] = target_pos
        state.target_quat[:] = target_quat
        state.data.mocap_pos[:, state.mocap_id] = target_pos
        state.data.mocap_quat[:, state.mocap_id] = target_quat
        state.gripper_hold_width = open_width

        for name in self._SAFETY_FIELDS:
            setattr(state, name, float("inf"))
        state.pos_action_bounds[:] = float("inf")
        self.environment.cfg.episode_length_s = (
            int(self.config["max_planning_steps"]) * self.env.control_dt
        )
        self.environment.episode_length_buf.zero_()
        state.actions.zero_()
        state.prev_actions.zero_()
        state.ee_linvel.zero_()
        state.ee_angvel.zero_()
        state.processed_wrist_wrench.zero_()

        settle_steps = int(self.config["placement_settle_steps"])
        positions: list[np.ndarray] = []
        for _ in range(settle_steps):
            state.apply_control(reset_controller=True)
            self.environment.sim.step()
            positions.append(_to_numpy(state.data.xpos[0, state.peg_body_id]).copy())
        self.environment.sim.forward()
        if len(positions) >= 2:
            window = min(
                len(positions),
                max(
                    2,
                    round(
                        int(self.config["stability_window_steps"])
                        * self.env.control_dt
                        / float(self.environment.physics_dt)
                    ),
                ),
            )
            drift = float(np.linalg.norm(positions[-1] - positions[-window]))
            if drift > float(self.config["position_tolerance_m"]):
                raise PlanningFailure(
                    "placement_unstable", f"table placement drifted {drift:.6f} m"
                )
        peg_velocity = _to_numpy(
            state.data.qvel[0, state.peg_qvel_adr : state.peg_qvel_adr + 6]
        )
        if np.linalg.norm(peg_velocity[:3]) > float(
            self.config["linear_velocity_tolerance_m_s"]
        ) or np.linalg.norm(peg_velocity[3:]) > float(
            self.config["angular_velocity_tolerance_rad_s"]
        ):
            raise PlanningFailure("placement_unstable", "table object is still moving")
        tilt = float(state.peg_tilt_deg()[0].item())
        if tilt > float(self.config["placement_tilt_tolerance_deg"]):
            raise PlanningFailure(
                "placement_unstable", f"table placement tilt is {tilt:.3f} deg"
            )
        settled_peg = _to_numpy(state.data.xpos[0, state.peg_body_id]).astype(
            np.float64
        )
        settled_quat = _to_numpy(state.data.xquat[0, state.peg_body_id]).astype(
            np.float64
        )
        settled_rotation = R.from_quat(settled_quat, scalar_first=True)
        hand_rotation = settled_rotation * self.target.hand_to_peg_rotation.inv()
        self._grasp_position = settled_peg - hand_rotation.apply(
            self.target.hand_to_peg_position
        )
        self._grasp_yaw = 0.0
        self._phase_ready_streak.clear()
        state.actions.zero_()
        state.prev_actions.zero_()
        state.ee_linvel.zero_()
        state.ee_angvel.zero_()
        state.prev_fingertip_pos[:] = state.data.site_xpos[:, state.pinch_site_id]
        state._prepared_step = -1
        state._noise_step = -1
        return self._grasp_position.copy(), self._grasp_yaw

    def _segment(
        self,
        start_position: np.ndarray,
        end_position: np.ndarray,
        start_yaw: float,
        end_yaw: float,
        gripper_start: float,
        gripper_end: float,
        phase: DemonstrationPhase,
        applied: np.ndarray,
        *,
        minimum_steps: int = 1,
    ) -> tuple[list[PlannedStep], np.ndarray]:
        dt = self.env.control_dt
        peak_scale = 1.875
        count = max(
            int(minimum_steps),
            math.ceil(
                peak_scale
                * float(np.linalg.norm(end_position - start_position))
                / (float(self.config["max_translation_speed_m_s"]) * dt)
            ),
            math.ceil(
                peak_scale
                * abs(_wrap_angle(end_yaw - start_yaw))
                / (float(self.config["max_yaw_speed_rad_s"]) * dt)
            ),
        )
        progress = _minimum_jerk(np.linspace(0.0, 1.0, count + 1)[1:])
        result: list[PlannedStep] = []
        previous_position = np.asarray(start_position, dtype=np.float64)
        previous_yaw = float(start_yaw)
        alpha = float(self.state.ema_factor)
        pos_scale = _to_numpy(self.state.pos_action_threshold)
        yaw_scale = float(self.state.rot_action_threshold[2].item())
        for value in progress:
            position = start_position + value * (end_position - start_position)
            yaw = _wrap_angle(start_yaw + value * _wrap_angle(end_yaw - start_yaw))
            desired = np.zeros(6, dtype=np.float64)
            desired[:3] = (position - previous_position) / pos_scale
            desired[5] = _wrap_angle(yaw - previous_yaw) / yaw_scale
            command = (desired - (1.0 - alpha) * applied) / alpha
            command = np.clip(command, -1.0, 1.0)
            applied = alpha * command + (1.0 - alpha) * applied
            width = gripper_start + float(value) * (gripper_end - gripper_start)
            result.append(
                PlannedStep(
                    action=np.asarray([*command, width], dtype=np.float32),
                    phase=phase,
                    target_position=np.asarray(position, dtype=np.float64),
                    target_yaw=float(yaw),
                )
            )
            previous_position = position
            previous_yaw = yaw
        return result, applied

    def _planned_steps(self) -> list[PlannedStep]:
        if self.target is None:
            raise RuntimeError("MJLab handoff target was not captured")
        snapshot = self.env.rollout_snapshot()
        start = np.asarray(snapshot.eef_pos, dtype=np.float64)
        open_width = float(self.config["initial_gripper_width_m"])
        closed_width = float(self._saved["gripper_width"])
        applied = np.zeros(6, dtype=np.float64)
        steps: list[PlannedStep] = []

        def add(
            start_position,
            end_position,
            phase,
            start_width,
            end_width,
            minimum_steps=1,
        ):
            nonlocal applied
            segment, applied = self._segment(
                np.asarray(start_position),
                np.asarray(end_position),
                0.0,
                0.0,
                start_width,
                end_width,
                phase,
                applied,
                minimum_steps=minimum_steps,
            )
            steps.extend(segment)

        grasp = self._grasp_position
        approach = grasp + np.asarray(
            [0.0, 0.0, float(self.config["pregrasp_clearance_m"])]
        )
        add(start, approach, DemonstrationPhase.APPROACH, open_width, open_width)
        add(approach, grasp, DemonstrationPhase.DESCEND, open_width, open_width)
        add(
            grasp,
            grasp,
            DemonstrationPhase.DESCEND,
            open_width,
            open_width,
            max(
                1,
                round(float(self.config["alignment_timeout_s"]) / self.env.control_dt),
            ),
        )
        close_ramp = max(
            1, round(float(self.config["close_ramp_s"]) / self.env.control_dt)
        )
        add(
            grasp,
            grasp,
            DemonstrationPhase.CLOSE,
            open_width,
            closed_width,
            close_ramp,
        )
        close_timeout = max(
            close_ramp,
            round(float(self.config["close_timeout_s"]) / self.env.control_dt),
        )
        if close_timeout > close_ramp:
            add(
                grasp,
                grasp,
                DemonstrationPhase.CLOSE,
                closed_width,
                closed_width,
                close_timeout - close_ramp,
            )
        lift, transfer_target = lift_transfer_waypoints(
            grasp,
            self.target.hand_position,
            float(self.config["lift_clearance_m"]),
        )
        add(grasp, lift, DemonstrationPhase.LIFT, closed_width, closed_width)
        add(
            lift,
            lift,
            DemonstrationPhase.LIFT,
            closed_width,
            closed_width,
            max(
                1,
                round(float(self.config["alignment_timeout_s"]) / self.env.control_dt),
            ),
        )
        add(
            lift,
            transfer_target,
            DemonstrationPhase.TRANSFER,
            closed_width,
            closed_width,
        )
        add(
            transfer_target,
            self.target.hand_position,
            DemonstrationPhase.HANDOFF,
            closed_width,
            closed_width,
        )
        add(
            self.target.hand_position,
            self.target.hand_position,
            DemonstrationPhase.HANDOFF,
            closed_width,
            closed_width,
            max(
                1, round(float(self.config["handoff_timeout_s"]) / self.env.control_dt)
            ),
        )
        if len(steps) > int(self.config["max_planning_steps"]):
            raise PlanningFailure(
                "planning_horizon",
                f"planned {len(steps)} steps, limit is "
                f"{self.config['max_planning_steps']}",
            )
        return steps

    def prepare(self, seed: int) -> list[PlannedStep]:
        self.target = self._capture_target()
        self._capture_runtime()
        self._stage(seed)
        return self._planned_steps()

    def stage_for_policy(self, seed: int) -> tuple[np.ndarray, float]:
        self.target = self._capture_target()
        self._capture_runtime()
        return self._stage(seed)

    def before_step(self, step: PlannedStep) -> np.ndarray:
        self.state.gripper_hold_width = float(step.action[6])
        current_position = _to_numpy(
            self.state.data.site_xpos[0, self.state.pinch_site_id]
        )
        command = np.zeros(6, dtype=np.float64)
        command[:3] = (np.asarray(step.target_position) - current_position) / _to_numpy(
            self.state.pos_action_threshold
        )
        command[5] = _wrap_angle(
            float(step.target_yaw) - float(self.state.current_yaw[0].item())
        ) / float(self.state.rot_action_threshold[2].item())
        return np.asarray(
            [*np.clip(command, -1.0, 1.0), float(step.action[6])],
            dtype=np.float32,
        )

    def _finger_contacts(self) -> set[int]:
        import torch

        contact = self.state.data.contact
        geom = contact.geom
        active = (
            torch.arange(
                contact.type.shape[0],
                device=self.state.device,
            )
            < self.state.data.nacon[0]
        )
        valid = active & (contact.type > 0) & (contact.worldid == 0)
        safe = geom.clamp(0, self.state.model.ngeom - 1)
        body0 = self._geom_body[safe[:, 0]]
        body1 = self._geom_body[safe[:, 1]]
        peg = self._body_ids["peg"]
        result: set[int] = set()
        for finger in (self._body_ids["left"], self._body_ids["right"]):
            mask = valid & (
                ((body0 == peg) & (body1 == finger))
                | ((body1 == peg) & (body0 == finger))
            )
            if bool(torch.any(mask)):
                result.add(int(finger))
        return result

    def _motion_stable(self) -> bool:
        snapshot = self.env.rollout_snapshot()
        return bool(
            np.linalg.norm(snapshot.eef_linvel)
            <= float(self.config["linear_velocity_tolerance_m_s"])
            and np.linalg.norm(snapshot.eef_angvel)
            <= float(self.config["angular_velocity_tolerance_rad_s"])
        )

    def _relative_errors(self) -> tuple[float, float, float, float]:
        if self.target is None:
            raise RuntimeError("MJLab handoff target was not captured")
        snapshot = self.env.rollout_snapshot()
        hand_position = np.asarray(snapshot.eef_pos, dtype=np.float64)
        hand_rotation = R.from_quat(snapshot.eef_quat_wxyz, scalar_first=True)
        peg_position = np.asarray(snapshot.held_pose_wxyz[:3], dtype=np.float64)
        peg_rotation = R.from_quat(snapshot.held_pose_wxyz[3:], scalar_first=True)
        relative_position = hand_rotation.inv().apply(peg_position - hand_position)
        relative_rotation = hand_rotation.inv() * peg_rotation
        return (
            float(np.linalg.norm(hand_position - self.target.hand_position)),
            float(
                np.rad2deg(
                    (
                        R.from_quat(self.target.hand_quaternion_wxyz, scalar_first=True)
                        * hand_rotation.inv()
                    ).magnitude()
                )
            ),
            float(np.linalg.norm(relative_position - self.target.hand_to_peg_position)),
            float(
                np.rad2deg(
                    (
                        self.target.hand_to_peg_rotation * relative_rotation.inv()
                    ).magnitude()
                )
            ),
        )

    def grasp_established(self) -> bool:
        import torch

        contact = self.state.data.contact
        active = (
            torch.arange(
                contact.type.shape[0],
                device=self.state.device,
            )
            < self.state.data.nacon[0]
        )
        valid = active & (
            (contact.type > 0) & (contact.worldid == 0) & (contact.dist <= 1.0e-5)
        )
        safe = contact.geom.clamp(0, self.state.model.ngeom - 1)
        body0 = self._geom_body[safe[:, 0]]
        body1 = self._geom_body[safe[:, 1]]
        peg = self._body_ids["peg"]
        supported = torch.zeros_like(valid)
        for support in (
            self._body_ids["table"],
            self._body_ids["fixture"],
        ):
            if support is None:
                continue
            supported |= valid & (
                ((body0 == peg) & (body1 == support))
                | ((body1 == peg) & (body0 == support))
            )
        return bool(
            len(self._finger_contacts()) >= 2 and not bool(torch.any(supported))
        )

    def phase_requires_completion(self, phase: DemonstrationPhase) -> bool:
        return phase in {
            DemonstrationPhase.DESCEND,
            DemonstrationPhase.CLOSE,
            DemonstrationPhase.HANDOFF,
        } or (
            phase == DemonstrationPhase.LIFT
            and getattr(self, "_fixture_body_id", None) is not None
        )

    def phase_complete(self, phase: DemonstrationPhase) -> bool:
        if phase == DemonstrationPhase.DESCEND:
            position = _to_numpy(self.state.data.site_xpos[0, self.state.pinch_site_id])
            ready = (
                np.linalg.norm(position - self._grasp_position)
                <= float(self.config["position_tolerance_m"])
                and self._motion_stable()
            )
        elif phase == DemonstrationPhase.CLOSE:
            _, _, relative_error, relative_angle = self._relative_errors()
            close_ramp_finished = np.isclose(
                float(self.state.gripper_hold_width),
                float(self._saved["gripper_width"]),
                atol=1.0e-6,
                rtol=0.0,
            )
            ready = (
                close_ramp_finished
                and len(self._finger_contacts()) >= 2
                and relative_error <= float(self.config["position_tolerance_m"])
                and relative_angle
                <= float(self.config["close_orientation_tolerance_deg"])
                and self._motion_stable()
            )
        elif phase == DemonstrationPhase.LIFT:
            lift = self._grasp_position + np.asarray(
                [0.0, 0.0, float(self.config["lift_clearance_m"])]
            )
            position = _to_numpy(self.state.data.site_xpos[0, self.state.pinch_site_id])
            ready = bool(
                np.linalg.norm(position - lift)
                <= float(self.config["position_tolerance_m"])
                and self.grasp_established()
                and self._motion_stable()
            )
        elif phase == DemonstrationPhase.HANDOFF:
            # Handoff readiness already includes pose, grasp, and motion checks.
            # Requiring another stability streak creates a visible idle period
            # before the unchanged RL rollout starts from its native reset state.
            return self._handoff_ready()
        else:
            return False
        if not ready:
            self._phase_ready_streak[phase] = 0
            return False
        streak = self._phase_ready_streak.get(phase, 0) + 1
        self._phase_ready_streak[phase] = streak
        return streak >= int(self.config["stability_window_steps"])

    def require_phase_complete(self, phase: DemonstrationPhase) -> None:
        reasons = {
            DemonstrationPhase.DESCEND: "grasp_alignment_timeout",
            DemonstrationPhase.CLOSE: "grasp_contact_failed",
            DemonstrationPhase.LIFT: "lift_clearance_timeout",
            DemonstrationPhase.HANDOFF: "handoff_timeout",
        }
        raise PlanningFailure(
            reasons.get(phase, "planning_phase_timeout"),
            f"{phase.name.lower()} did not satisfy its stable switch condition",
        )

    def _handoff_ready(self) -> bool:
        if not self.grasp_established():
            return False
        hand_error, hand_angle, relative_error, relative_angle = self._relative_errors()
        return bool(
            hand_error <= float(self.config["position_tolerance_m"])
            and hand_angle <= float(self.config["hand_orientation_tolerance_deg"])
            and relative_error <= float(self.config["handoff_position_tolerance_m"])
            and relative_angle
            <= float(self.config["handoff_orientation_tolerance_deg"])
            and self._motion_stable()
        )

    def try_activate_insertion(self) -> bool:
        if not self._handoff_ready():
            return False
        self.validate_and_restore_handoff()
        return True

    def validate_and_restore_handoff(self) -> None:
        import torch

        if not self._handoff_ready():
            hand_error, hand_angle, relative_error, relative_angle = (
                self._relative_errors()
            )
            raise PlanningFailure(
                "handoff_pose_mismatch",
                "handoff errors: "
                f"hand={hand_error:.6f}m/{hand_angle:.3f}deg, "
                f"relative={relative_error:.6f}m/{relative_angle:.3f}deg",
            )
        torch.cuda.set_rng_state(self._saved["rng_state"], self.state.device)
        for key, value in self._saved["episode_noise"].items():
            self.state.episode_noise[key].copy_(value)
        for key, value in self._saved["step_noise"].items():
            self.state.step_noise[key].copy_(value)
        self.state.fixed_pos_obs_noise.copy_(self._saved["fixed_noise"])
        self.state.gripper_hold_width = float(self._saved["gripper_width"])
        self.state.pos_action_bounds.copy_(self._saved["position_bounds"])
        self.environment.cfg.episode_length_s = float(self._saved["episode_length_s"])
        for name, value in self._saved["safety"].items():
            setattr(self.state, name, float(value))
        self.environment.episode_length_buf.zero_()
        self.state.actions.zero_()
        self.state.prev_actions.zero_()
        self.state.ee_linvel.zero_()
        self.state.ee_angvel.zero_()
        self.state.prev_fingertip_pos[:] = self.state.data.site_xpos[
            :, self.state.pinch_site_id
        ]
        self.state.processed_wrist_wrench.zero_()
        self.state._prepared_step = -1
        self.state._invalid_physics_step = -1
        self.state._noise_step = -1

    def apply_policy_gripper(self, gripper_width: float) -> None:
        if not np.isfinite(gripper_width) or not 0.0 <= gripper_width <= 0.08:
            raise ValueError("gripper width must be finite and in [0.0, 0.08]")
        self.state.gripper_hold_width = float(gripper_width)

    def validate_runtime_collision(self, phase: DemonstrationPhase) -> None:
        import torch

        contact = self.state.data.contact
        active = (
            torch.arange(
                contact.type.shape[0],
                device=self.state.device,
            )
            < self.state.data.nacon[0]
        )
        valid = active & (
            (contact.type > 0) & (contact.worldid == 0) & (contact.dist < -1.0e-6)
        )
        for index in _to_numpy(valid.nonzero().flatten()):
            geom1, geom2 = (
                int(value) for value in _to_numpy(contact.geom[int(index)]).tolist()
            )
            body1 = int(self.state.model.geom_bodyid[geom1])
            body2 = int(self.state.model.geom_bodyid[geom2])
            bodies = {body1, body2}
            robot = self._body_ids["robot"]
            peg = self._body_ids["peg"]
            if not bodies & (robot | {peg}):
                continue
            if body1 in robot and body2 in robot:
                continue
            if peg in bodies and bodies & {
                self._body_ids["left"],
                self._body_ids["right"],
            }:
                continue
            if peg in bodies and self._body_ids["table"] in bodies:
                peg_height = float(
                    self.state.data.xpos[0, peg, 2].item() - self._table_top
                )
                if phase < DemonstrationPhase.LIFT or peg_height < float(
                    self.config["minimum_lift_m"]
                ):
                    continue
            fixture = self._body_ids["fixture"]
            if fixture is not None and peg in bodies and fixture in bodies:
                peg_height = float(
                    self.state.data.xpos[0, peg, 2].item() - self._table_top
                )
                if phase < DemonstrationPhase.LIFT or peg_height < float(
                    self.config["minimum_lift_m"]
                ):
                    continue
            if (
                phase == DemonstrationPhase.HANDOFF
                and peg in bodies
                and self._body_ids["socket"] in bodies
            ):
                continue
            name1 = self.state.model.body(body1).name or f"body_{body1}"
            name2 = self.state.model.body(body2).name or f"body_{body2}"
            raise PlanningFailure(
                "illegal_collision",
                f"illegal contact {name1}<->{name2}",
            )

    def raw_observation(self) -> dict[str, np.ndarray]:
        return self.env.raw_observation()


__all__ = [
    "MjlabBenchmarkEnvironment",
    "MjlabCollectionPolicy",
    "MjlabCollectionVecAdapter",
    "MjlabGraspThenInsertAdapter",
    "make_mjlab_benchmark_environment",
    "make_mjlab_collection_runtime",
]
