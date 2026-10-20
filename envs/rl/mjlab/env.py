from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Mapping

import mujoco
import numpy as np
import torch
from tensordict import TensorDict

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import time_out
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.event_manager import (
    EventTermCfg,
    RecomputeLevel,
    requires_model_fields,
)
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer import ViewerConfig

from envs import assets as insert_assets
from envs.rl.mjlab.state import SingleArmInsertState
from envs.tasks import BackendId, resolve_task


_XML_PATH = insert_assets.SINGLE_XML_PATH

FORCEBENCH_STEP_METRICS_KEY = "forcebench_step_metrics"
FORCEBENCH_DIAGNOSTIC_METRICS_KEY = "forcebench_diagnostic_metrics"
REWARD_COMPONENT_KEYS = (
    "reward_xy",
    "reward_z",
    "reward_orientation",
    "reward_action",
    "reward_action_gradient",
    "reward_engage_half",
    "reward_engage",
    "reward_success",
    "reward_force_limit",
    "reward_qacc_risk",
    "reward_qacc_invalid",
    "reward_mesh_progress",
    "reward_strict_descent",
    "reward_aerial_yaw",
)
SIM2REAL_REWARD_COMPONENT_KEYS = (
    "reward_keypoint_alignment",
    "reward_roll_pitch_alignment",
    "reward_square_yaw_alignment",
    "reward_axial_action",
    "reward_time_penalty",
    "reward_torque_limit",
    "reward_sim2real_hard_failure",
)
INVALID_REASON_METRIC_KEYS = (
    "invalid_non_finite_state",
    "invalid_non_finite_reward",
    "invalid_non_finite_qacc",
    "invalid_qacc_limit",
    "invalid_finger_peg_penetration",
    "invalid_peg_socket_penetration",
    "invalid_peg_table_penetration",
    "invalid_peg_tilt",
    "invalid_grasp_separation",
)
SIM2REAL_INVALID_REASON_METRIC_KEYS = (
    "invalid_sim2real_workspace",
)
PHYSICS_DIAGNOSTIC_METRIC_KEYS = (
    "physics_world_steps",
    "active_contacts_sum",
    "active_contacts_over_50pct_world_steps",
    "active_contacts_over_80pct_world_steps",
    "nefc_sum",
    "nefc_over_50pct_world_steps",
    "nefc_over_80pct_world_steps",
    "solver_iterations_sum",
    "overflow_nefc_world_steps",
    "overflow_njmax_nnz_world_steps",
    "overflow_broadphase_world_steps",
    "overflow_narrowphase_world_steps",
    "overflow_ccd_world_steps",
    "first_success_events",
    "first_strict_success_events",
    "post_success_world_steps",
    "post_success_downward_world_steps",
    "post_success_invalid_envs",
    "post_success_invalid_qacc",
    "same_step_success_invalid_qacc",
    "post_success_invalid_penetration",
)
DIAGNOSTIC_METRIC_KEYS = (
    "actual_invalid_envs",
    "batch_emergency_resets",
    "peer_truncations",
    "reset_invariant_violations",
    *INVALID_REASON_METRIC_KEYS,
    *PHYSICS_DIAGNOSTIC_METRIC_KEYS,
)


def reward_component_keys(task_id: str) -> tuple[str, ...]:
    if task_id == "sim2real_insert":
        return REWARD_COMPONENT_KEYS + SIM2REAL_REWARD_COMPONENT_KEYS
    return REWARD_COMPONENT_KEYS


def invalid_reason_metric_keys(task_id: str) -> tuple[str, ...]:
    if task_id == "sim2real_insert":
        return INVALID_REASON_METRIC_KEYS + SIM2REAL_INVALID_REASON_METRIC_KEYS
    return INVALID_REASON_METRIC_KEYS


def diagnostic_metric_keys(task_id: str) -> tuple[str, ...]:
    return (
        "actual_invalid_envs",
        "batch_emergency_resets",
        "peer_truncations",
        "reset_invariant_violations",
        *invalid_reason_metric_keys(task_id),
        *PHYSICS_DIAGNOSTIC_METRIC_KEYS,
    )


def _task_spec(
    asset_id: str | None = None,
    include_grasp_fixture: bool = False,
    rigid_grip: Mapping[str, Any] | None = None,
) -> mujoco.MjSpec:
    asset = insert_assets.load_insert_asset(asset_id) if asset_id else None
    if include_grasp_fixture and asset is not None:
        fixture = asset.grasp_fixture
        if fixture is not None and not fixture.supports_backend("mjlab"):
            raise ValueError(
                f"Grasp fixture {fixture.fixture_id!r} does not support mjlab"
            )
    xml_path = (
        insert_assets.build_insert_arena_xml(
            asset,
            bimanual=False,
            include_grasp_fixture=include_grasp_fixture,
        )
        if asset
        else _XML_PATH
    )
    spec = mujoco.MjSpec.from_file(str(xml_path))
    if rigid_grip is not None and bool(rigid_grip.get("enabled", False)):
        if asset is None:
            raise ValueError("Sim2Real rigid grip requires an explicit insert asset")
        spec.add_equality(
            name=str(rigid_grip["equality_name"]),
            type=mujoco.mjtEq.mjEQ_WELD,
            # The episode-specific relative pose is written after reset.  The
            # constraint must stay disabled while the free peg is positioned.
            data=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            active=0,
            name1="panda_hand",
            name2=str(asset.names["peg_body"]),
            objtype=mujoco.mjtObj.mjOBJ_BODY,
            solref=list(rigid_grip["solref"]),
            solimp=list(rigid_grip["solimp"]),
        )
    # MuJoCo Warp initializes static geom transforms once when the GPU model is
    # created.  Runtime writes to model.body_pos/body_quat therefore move the
    # rendered body without moving its collision geometry.  The socket and
    # height-randomized table are fixed-base kinematic props, so model them as
    # mocap bodies and randomize their per-world mjData poses instead.
    socket_body_name = (
        str(asset.names["socket_body"]) if asset else insert_assets.DEFAULT_SOCKET_BODY
    )
    for body_name in (socket_body_name, "table"):
        body = spec.body(body_name)
        for joint in list(body.joints):
            spec.delete(joint)
        body.mocap = True
    if asset:
        socket_body = spec.body(socket_body_name)
        socket_body.pos = insert_assets.GENERATED_SOCKET_INIT_POS
        socket_body.quat = insert_assets.GENERATED_SOCKET_INIT_QUAT
        # Generated CPU arenas drop the upstream keyframe while replacing the
        # round asset includes. Once the socket is represented as a GPU-safe
        # mocap body, the qpos layout matches the round baseline again. Restore
        # the same 7 arm + 2 finger + 7 peg-pose home state required by MJLab.
        if asset.shape == "gear_assembly":
            spec.add_key(name="home", qpos=spec.compile().qpos0.tolist())
        else:
            spec.add_key(
                name="home",
                qpos=[
                    *insert_assets.PANDA_HOME,
                    0.04,
                    0.04,
                    *insert_assets.GENERATED_PEG_INIT_POS,
                    *insert_assets.GENERATED_PEG_INIT_QUAT,
                ],
            )
    # MuJoCo Warp does not implement the CPU XML's noslip pass.  Make the
    # task-contract override explicit before MJLab attaches the Entity, instead
    # of relying on its parent-option conflict policy.
    spec.option.noslip_iterations = 0
    spec.option.noslip_tolerance = 1.0e-6
    return spec


@dataclass(kw_only=True)
class SingleArmInsertActionCfg(ActionTermCfg):
    task_config: Mapping[str, Any]
    state_cls: type[SingleArmInsertState] = SingleArmInsertState

    def build(self, env: Any) -> "SingleArmInsertAction":
        return SingleArmInsertAction(self, env)


class SingleArmInsertAction(ActionTerm):
    cfg: SingleArmInsertActionCfg

    def __init__(self, cfg: SingleArmInsertActionCfg, env: Any):
        super().__init__(cfg, env)
        self._forcebench_env = env
        if hasattr(env, "forcebench_state"):
            raise RuntimeError("ForceBench MJLab state was initialized more than once")
        env.forcebench_state = cfg.state_cls(env, cfg.task_config)
        self.state: SingleArmInsertState = env.forcebench_state
        self._raw_action = torch.zeros(env.num_envs, 6, device=env.device)

    @property
    def action_dim(self) -> int:
        return 6

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_action

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_action[:] = actions
        imitation_mode = getattr(
            self._forcebench_env,
            "_forcebench_imitation_action_mode",
            None,
        )
        if imitation_mode is not None:
            self.state.process_imitation_action(
                actions,
                clamp_and_bound=imitation_mode == "rl_clamp_workspace",
            )
        else:
            self.state.process_action(actions)

    def apply_actions(self) -> None:
        self.state.apply_control(reset_controller=False)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._raw_action[env_ids] = 0.0


@requires_model_fields(
    "body_mass",
    "body_inertia",
    "body_gravcomp",
    "geom_size",
    "geom_solref",
    "geom_solimp",
    "actuator_gainprm",
    "actuator_biasprm",
    "actuator_forcerange",
    recompute=RecomputeLevel.set_const,
)
def reset_single_arm_insert(env: Any, env_ids: torch.Tensor) -> None:
    env.forcebench_state.reset(env_ids)


@requires_model_fields(
    "body_mass",
    "body_inertia",
    "body_gravcomp",
    "geom_size",
    "geom_solref",
    "geom_solimp",
    "geom_friction",
    "actuator_gainprm",
    "actuator_biasprm",
    "actuator_forcerange",
    "eq_data",
    recompute=RecomputeLevel.set_const,
)
def reset_sim2real_insert(env: Any, env_ids: torch.Tensor) -> None:
    """Reset Sim2Real worlds with episode-specific rigid-grip weld data."""
    env.forcebench_state.reset(env_ids)


def actor_observation(env: Any) -> torch.Tensor:
    return env.forcebench_state.actor_observation()


def critic_observation(env: Any) -> torch.Tensor:
    if not bool(env.forcebench_state.config["policy"]["asymmetric"]["enabled"]):
        return env.forcebench_state.actor_observation()
    return env.forcebench_state.critic_observation()


def task_reward(env: Any) -> torch.Tensor:
    return env.forcebench_state.reward()


def invalid_physics(env: Any) -> torch.Tensor:
    return env.forcebench_state.invalid_physics()


def sim2real_success(env: Any) -> torch.Tensor:
    runtime = env.forcebench_state.sim2real_cfg.get("_runtime", {})
    if not bool(runtime.get("success_termination_enabled", True)):
        return torch.zeros(
            env.forcebench_state.num_envs,
            device=env.forcebench_state.device,
            dtype=torch.bool,
        )
    return env.forcebench_state.success_termination()


def peer_invalid_time_out(env: Any) -> torch.Tensor:
    """Truncate healthy peers when any world requires an emergency reset."""
    invalid = invalid_physics(env)
    return torch.any(invalid).expand_as(invalid) & ~invalid


def synchronized_time_out(env: Any) -> torch.Tensor:
    """Keep horizon exits as timeouts without bootstrapping invalid worlds."""
    invalid = invalid_physics(env)
    return time_out(env) & ~invalid


def success_metric(env: Any) -> torch.Tensor:
    return env.forcebench_state.success().float()


def wrist_force_metric(env: Any) -> torch.Tensor:
    env.forcebench_state.prepare_post_step()
    return torch.linalg.vector_norm(
        env.forcebench_state.processed_wrist_wrench[:, :3], dim=-1
    )


def invalid_metric(env: Any) -> torch.Tensor:
    return env.forcebench_state.invalid_physics().float()


def reward_component_metric(env: Any, key: str) -> torch.Tensor:
    components = env.forcebench_state.reward_components
    if key not in components:
        env.forcebench_state.reward()
    return env.forcebench_state.reward_components.get(
        key,
        torch.zeros(env.num_envs, device=env.device),
    )


class ForceBenchManagerBasedRlEnv(ManagerBasedRlEnv):
    """MJLab environment with terminal metrics and named-camera rendering."""

    def render_camera(self, camera: str) -> np.ndarray:
        """Render one named MuJoCo camera from the selected GPU world."""
        if self.render_mode != "rgb_array" or self._offline_renderer is None:
            raise RuntimeError("Named-camera rendering requires render_mode='rgb_array'")
        debug_callback = (
            self.update_visualizers if hasattr(self, "update_visualizers") else None
        )
        self._offline_renderer.update(
            self.sim.data,
            debug_vis_callback=debug_callback,
            camera=camera,
        )
        return self._offline_renderer.render()

    def step(self, action: torch.Tensor):
        task_id = str(self.forcebench_state.cfg["task_id"])
        component_keys = reward_component_keys(task_id)
        invalid_keys = invalid_reason_metric_keys(task_id)
        diagnostic_keys = diagnostic_metric_keys(task_id)
        for key in (
            "terminal_env_ids",
            "terminal_observation",
            "terminal_success",
            "terminal_strict_success",
            "terminal_phase_error_rad",
            "terminal_connector_yaw_error_rad",
            "terminal_task_diagnostics",
            "terminal_peg_socket_penetration_m",
            "terminal_root_to_socket_xy_m",
            "terminal_root_to_socket_z_m",
            "terminal_tip_to_socket_xy_m",
            "terminal_tip_to_socket_z_m",
            "terminal_peg_tilt_deg",
            "terminal_insertion_depth_m",
            "terminal_center_error_m",
            "terminal_roll_pitch_error_rad",
            "terminal_yaw_error_rad",
            "terminal_wrist_force_n",
            "terminal_wrist_torque_nm",
            "terminal_invalid_physics",
            "terminal_invalid_reason_code",
            "terminal_episode_physics_diagnostics",
        ):
            self.extras.pop(key, None)
        result = super().step(action)
        # CPU/SB3 averages these values over every environment step in the
        # rollout. MetricsManager only emits episode means during reset.
        self.extras[FORCEBENCH_STEP_METRICS_KEY] = {
            key: self.forcebench_state.reward_components.get(
                key,
                torch.zeros(self.num_envs, device=self.device),
            )
            for key in component_keys
        }
        terminal_invalid = self.extras.get("terminal_invalid_physics")
        if terminal_invalid is None:
            actual_invalid = torch.zeros((), device=self.device)
            batch_emergency = torch.zeros((), device=self.device)
            peer_truncations = torch.zeros((), device=self.device)
        else:
            invalid_count = torch.count_nonzero(terminal_invalid)
            emergency = invalid_count > 0
            actual_invalid = invalid_count.to(torch.float32)
            batch_emergency = emergency.to(torch.float32)
            peer_truncations = torch.where(
                emergency,
                torch.count_nonzero(
                    self.reset_time_outs & ~self.reset_terminated
                ).to(torch.float32),
                torch.zeros((), device=self.device),
            )
        terminal_reason = self.extras.get("terminal_invalid_reason_code")
        if terminal_reason is None:
            invalid_reason_counts = torch.zeros(
                len(invalid_keys), device=self.device
            )
        else:
            invalid_reason_counts = torch.stack(
                [
                    torch.count_nonzero(terminal_reason == code).to(
                        torch.float32
                    )
                    for code in range(1, len(invalid_keys) + 1)
                ]
            )
        diagnostics = {
            "actual_invalid_envs": actual_invalid,
            "batch_emergency_resets": batch_emergency,
            "peer_truncations": peer_truncations,
            "reset_invariant_violations": (
                self.forcebench_state.consume_reset_invariant_violations()
            ),
            **{
                key: count
                for key, count in zip(
                    invalid_keys,
                    invalid_reason_counts,
                    strict=True,
                )
            },
        }
        diagnostics.update(
            self.forcebench_state.last_step_physics_diagnostics()
        )
        zero = torch.zeros((), device=self.device)
        self.extras[FORCEBENCH_DIAGNOSTIC_METRICS_KEY] = {
            key: diagnostics.get(key, zero)
            for key in diagnostic_keys
        }
        return result

    def step_imitation_action(
        self,
        action: torch.Tensor,
        *,
        mode: str = "direct",
    ):
        """Execute one applied IL action without adding a second RL EMA."""

        if mode not in {"direct", "rl_clamp_workspace"}:
            raise ValueError(f"Unsupported MJLab imitation action mode={mode!r}")
        self._forcebench_imitation_action_mode = mode
        try:
            return self.step(action)
        finally:
            self._forcebench_imitation_action_mode = None

    def _reset_idx(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(
                self.num_envs,
                device=self.device,
                dtype=torch.long,
            )
        else:
            env_ids = env_ids.to(device=self.device, dtype=torch.long)
        independent_resets = (
            hasattr(self, "forcebench_state")
            and self.forcebench_state.cfg.get("reset_mode", "synchronized")
            == "independent"
        )
        if not independent_resets and len(env_ids) != self.num_envs:
            raise RuntimeError(
                "Single-arm MJLab reset must include every rank-local "
                "environment; partial reset would advance active worlds during "
                "grasp settlement"
            )
        if (
            len(env_ids) > 0
            and int(self.common_step_counter) > 0
            and hasattr(self, "forcebench_state")
        ):
            task_id = str(self.forcebench_state.cfg["task_id"])
            if task_id == "sim2real_insert":
                terminal_success = self.forcebench_state.success_termination()
                terminal_strict_success = terminal_success
            else:
                terminal_success = self.forcebench_state.success()
                terminal_strict_success = self.forcebench_state.strict_success()
            self.extras["terminal_env_ids"] = env_ids.clone()
            self.extras["terminal_observation"] = TensorDict(
                {
                    "actor": actor_observation(self)[env_ids].clone(),
                    "critic": critic_observation(self)[env_ids].clone(),
                },
                batch_size=[len(env_ids)],
                device=self.device,
            )
            self.extras["terminal_success"] = terminal_success[env_ids].clone()
            self.extras["terminal_strict_success"] = terminal_strict_success[
                env_ids
            ].clone()
            root_xy, root_z = self.forcebench_state.root_to_socket_metrics()
            tip_xy, tip_z = self.forcebench_state.tip_to_socket_metrics()
            terminal_metrics = {
                "terminal_phase_error_rad": (
                    self.forcebench_state.symmetry_yaw_error_rad()
                ),
                # Retained as a compatibility alias for existing connector
                # evaluation artifacts.
                "terminal_connector_yaw_error_rad": (
                    self.forcebench_state.connector_yaw_error_rad()
                ),
                "terminal_peg_socket_penetration_m": (
                    self.forcebench_state.peg_socket_penetration_m()
                ),
                "terminal_root_to_socket_xy_m": root_xy,
                "terminal_root_to_socket_z_m": root_z,
                "terminal_tip_to_socket_xy_m": tip_xy,
                "terminal_tip_to_socket_z_m": tip_z,
                "terminal_peg_tilt_deg": self.forcebench_state.peg_tilt_deg(),
                "terminal_wrist_force_n": torch.linalg.vector_norm(
                    self.forcebench_state.processed_wrist_wrench[:, :3], dim=-1
                ),
                "terminal_wrist_torque_nm": torch.linalg.vector_norm(
                    self.forcebench_state.processed_wrist_wrench[:, 3:], dim=-1
                ),
            }
            if hasattr(self.forcebench_state, "insertion_alignment_metrics"):
                depth, center, roll_pitch, yaw = (
                    self.forcebench_state.insertion_alignment_metrics()
                )
                terminal_metrics.update(
                    {
                        "terminal_insertion_depth_m": depth,
                        "terminal_center_error_m": center,
                        "terminal_roll_pitch_error_rad": roll_pitch,
                        "terminal_yaw_error_rad": yaw,
                    }
                )
            self.extras.update(
                {
                    key: value[env_ids].clone()
                    for key, value in terminal_metrics.items()
                }
            )
            self.extras["terminal_task_diagnostics"] = {
                key: value[env_ids].clone()
                for key, value in self.forcebench_state.task_diagnostics().items()
            }
            self.extras["terminal_invalid_physics"] = (
                self.forcebench_state.invalid_physics()[env_ids].clone()
            )
            self.extras["terminal_invalid_reason_code"] = (
                self.forcebench_state.invalid_reason_code[env_ids].clone()
            )
            terminal_physics = (
                self.forcebench_state.terminal_episode_physics_diagnostics(
                    env_ids
                )
            )
            if terminal_physics:
                self.extras["terminal_episode_physics_diagnostics"] = (
                    terminal_physics
                )
        super()._reset_idx(env_ids)


def make_single_arm_insert_env_cfg(
    config: Mapping[str, Any],
    *,
    num_envs: int,
    seed: int,
    include_grasp_fixture: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Build the MJLab environment while preserving the CPU task contract."""
    actor_group = ObservationGroupCfg(
        {"policy": ObservationTermCfg(func=actor_observation)},
        enable_corruption=False,
    )
    critic_group = ObservationGroupCfg(
        {"state": ObservationTermCfg(func=critic_observation)},
        enable_corruption=False,
    )
    asset_id = config["environment"].get("asset_id")
    resolved_task = resolve_task(
        str(config["environment"]["task_id"]),
        asset_id,
        BackendId.MJLAB,
    )
    state_cls: type[SingleArmInsertState] = SingleArmInsertState
    nconmax = 256
    njmax = 2048
    impratio = 1.0
    cone = "pyramidal"
    if resolved_task.task_id == "gear_assembly":
        from envs.rl.mjlab.gear_assembly import GearAssemblyState

        state_cls = GearAssemblyState
        parameters = resolved_task.asset.task_parameters
        nconmax = int(parameters["mjlab_nconmax"])
        njmax = int(parameters["mjlab_njmax"])
        impratio = float(parameters["mjlab_impratio"])
        cone = str(parameters["mjlab_cone"])
    elif resolved_task.task_id == "sim2real_insert":
        from envs.rl.mjlab.sim2real_state import Sim2RealInsertState

        state_cls = Sim2RealInsertState
    rigid_grip = (
        config["environment"]["sim2real"]["rigid_grip"]
        if resolved_task.task_id == "sim2real_insert"
        else None
    )
    reset_func = (
        reset_sim2real_insert
        if resolved_task.task_id == "sim2real_insert"
        else reset_single_arm_insert
    )
    independent_resets = (
        config["environment"].get("reset_mode", "synchronized") == "independent"
    )
    terminations = {
        "invalid_physics": TerminationTermCfg(
            func=invalid_physics,
            time_out=False,
        ),
        "time_out": TerminationTermCfg(
            func=synchronized_time_out,
            time_out=True,
        ),
    }
    if resolved_task.task_id == "sim2real_insert":
        terminations["stable_success"] = TerminationTermCfg(
            func=sim2real_success,
            time_out=False,
        )
    component_keys = reward_component_keys(resolved_task.task_id)
    if not independent_resets:
        terminations["peer_invalid_time_out"] = TerminationTermCfg(
            func=peer_invalid_time_out,
            time_out=True,
        )
    return ManagerBasedRlEnvCfg(
        decimation=10,
        scene=SceneCfg(
            num_envs=num_envs,
            env_spacing=2.0,
            entities={
                "task": EntityCfg(
                    spec_fn=partial(
                        _task_spec,
                        asset_id=asset_id,
                        include_grasp_fixture=include_grasp_fixture,
                        rigid_grip=rigid_grip,
                    ),
                    # MJLab rewrites the root body pose from ``init_state`` while
                    # attaching an entity.  Preserve the Panda base transform
                    # authored in insertjoco_panda_hand.xml instead of accepting
                    # the generic identity default.
                    init_state=EntityCfg.InitialStateCfg(
                        pos=(-0.8, 0.0, 0.924),
                        joint_pos=None,
                    ),
                )
            },
        ),
        observations={"actor": actor_group, "critic": critic_group},
        actions={
            "cartesian_delta": SingleArmInsertActionCfg(
                entity_name="task",
                task_config=config,
                state_cls=state_cls,
            )
        },
        events={
            "reset_task": EventTermCfg(func=reset_func, mode="reset")
        },
        rewards={"task": RewardTermCfg(func=task_reward, weight=1.0)},
        # Synchronized mode preserves the historical emergency-reset contract.
        # Independent mode omits peer_invalid_time_out so only a genuinely
        # invalid world terminates and resets.
        terminations=terminations,
        metrics={
            "success": MetricsTermCfg(func=success_metric),
            "wrist_force": MetricsTermCfg(func=wrist_force_metric),
            "invalid_physics": MetricsTermCfg(func=invalid_metric),
            **{
                key: MetricsTermCfg(
                    func=reward_component_metric,
                    params={"key": key},
                )
                for key in component_keys
            },
        },
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.WORLD,
            distance=1.5,
            elevation=-20.0,
            azimuth=135.0,
        ),
        sim=SimulationCfg(
            nconmax=nconmax,
            njmax=njmax,
            mujoco=MujocoCfg(
                timestep=0.002,
                integrator="euler",
                impratio=impratio,
                cone=cone,
                jacobian="auto",
                solver="newton",
                iterations=100,
                tolerance=1.0e-8,
                ls_iterations=50,
                ls_tolerance=0.01,
                ccd_iterations=50,
            ),
        ),
        episode_length_s=10.0,
        is_finite_horizon=False,
        auto_reset=True,
        scale_rewards_by_dt=False,
        seed=seed,
    )
