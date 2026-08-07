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
from envs.rl.mjlab import wall_pivot_config
from envs.rl.mjlab.state import SingleArmInsertState
from envs.rl.mjlab.wall_pivot_state import WallPivotState
from envs.tasks import BackendId, resolve_task


_XML_PATH = insert_assets.SINGLE_XML_PATH
_WALL_PIVOT_XML_PATH = (
    insert_assets.SINGLE_XML_PATH.parent / "wall_pivot" / "arena_wall_pivot.xml"
)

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
    "reward_mesh_progress",
    "reward_strict_descent",
    "reward_aerial_yaw",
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
DIAGNOSTIC_METRIC_KEYS = (
    "actual_invalid_envs",
    "batch_emergency_resets",
    "peer_truncations",
    "reset_invariant_violations",
    *INVALID_REASON_METRIC_KEYS,
)


def _task_spec(
    asset_id: str | None = None,
    include_grasp_fixture: bool = False,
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
        if bool(
            getattr(self._forcebench_env, "_forcebench_imitation_action", False)
        ):
            self.state.process_imitation_action(actions)
        else:
            self.state.process_action(actions)

    def apply_actions(self) -> None:
        self.state.apply_control(reset_controller=False)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._raw_action[env_ids] = 0.0


def _wall_pivot_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(_WALL_PIVOT_XML_PATH))
    spec.add_key(
        name="home",
        qpos=[
            *insert_assets.PANDA_HOME,
            0.0,
            0.0,
            0.1,
            0.0,
            1.0,
            0.7071067811865476,
            0.0,
            0.7071067811865476,
            0.0,
        ],
    )
    spec.option.noslip_iterations = 0
    spec.option.noslip_tolerance = 1.0e-6
    return spec


@dataclass(kw_only=True)
class WallPivotActionCfg(ActionTermCfg):
    task_config: Mapping[str, Any]

    def build(self, env: Any) -> "WallPivotAction":
        return WallPivotAction(self, env)


class WallPivotAction(ActionTerm):
    cfg: WallPivotActionCfg

    def __init__(self, cfg: WallPivotActionCfg, env: Any):
        super().__init__(cfg, env)
        self._forcebench_env = env
        if hasattr(env, "forcebench_state"):
            raise RuntimeError("ForceBench MJLab state was initialized more than once")
        env.forcebench_state = WallPivotState(env, cfg.task_config)
        self.state: WallPivotState = env.forcebench_state
        self._raw_action = torch.zeros(env.num_envs, 6, device=env.device)

    @property
    def action_dim(self) -> int:
        return 6

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_action

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_action[:] = actions
        if bool(getattr(self._forcebench_env, "_forcebench_imitation_action", False)):
            self.state.process_imitation_action(actions)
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
    "geom_size",
    "geom_solref",
    "geom_solimp",
    "geom_friction",
    "actuator_gainprm",
    "actuator_biasprm",
    "actuator_forcerange",
    recompute=RecomputeLevel.set_const,
)
def reset_wall_pivot(env: Any, env_ids: torch.Tensor) -> None:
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


def _reward_component_keys(env: Any) -> tuple[str, ...]:
    if isinstance(getattr(env, "forcebench_state", None), WallPivotState):
        return wall_pivot_config.REWARD_COMPONENT_KEYS
    return REWARD_COMPONENT_KEYS


def _invalid_reason_metric_keys(env: Any) -> tuple[str, ...]:
    if isinstance(getattr(env, "forcebench_state", None), WallPivotState):
        return (
            "invalid_non_finite_state",
            "invalid_non_finite_reward",
            "invalid_box_fallen_or_hand_contact",
        )
    return INVALID_REASON_METRIC_KEYS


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
            "terminal_wrist_force_n",
            "terminal_wall_pivot_theta_rad",
            "terminal_wall_pivot_gap_m",
            "terminal_wall_pivot_box_y_m",
            "terminal_invalid_physics",
            "terminal_invalid_reason_code",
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
            for key in _reward_component_keys(self)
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
        reason_keys = _invalid_reason_metric_keys(self)
        if terminal_reason is None:
            invalid_reason_counts = torch.zeros(len(reason_keys), device=self.device)
        else:
            invalid_reason_counts = torch.stack(
                [
                    torch.count_nonzero(terminal_reason == code).to(
                        torch.float32
                    )
                    for code in range(1, len(reason_keys) + 1)
                ]
            )
        self.extras[FORCEBENCH_DIAGNOSTIC_METRICS_KEY] = {
            "actual_invalid_envs": actual_invalid,
            "batch_emergency_resets": batch_emergency,
            "peer_truncations": peer_truncations,
            "reset_invariant_violations": (
                self.forcebench_state.consume_reset_invariant_violations()
                if hasattr(
                    self.forcebench_state,
                    "consume_reset_invariant_violations",
                )
                else torch.zeros((), device=self.device)
            ),
            **{
                key: count
                for key, count in zip(
                    reason_keys,
                    invalid_reason_counts,
                    strict=True,
                )
            },
        }
        return result

    def step_imitation_action(self, action: torch.Tensor):
        """Execute one IL action without RL clipping, workspace bounds, or EMA."""

        self._forcebench_imitation_action = True
        try:
            return self.step(action)
        finally:
            self._forcebench_imitation_action = False

    def _reset_idx(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(
                self.num_envs,
                device=self.device,
                dtype=torch.long,
            )
        else:
            env_ids = env_ids.to(device=self.device, dtype=torch.long)
        expected = torch.arange(
            self.num_envs,
            device=self.device,
            dtype=torch.long,
        )
        if len(env_ids) != self.num_envs or not torch.equal(
            torch.sort(env_ids).values, expected
        ):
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
            self.extras["terminal_env_ids"] = env_ids.clone()
            self.extras["terminal_observation"] = TensorDict(
                {
                    "actor": actor_observation(self)[env_ids].clone(),
                    "critic": critic_observation(self)[env_ids].clone(),
                },
                batch_size=[len(env_ids)],
                device=self.device,
            )
            self.extras["terminal_success"] = (
                self.forcebench_state.success()[env_ids].clone()
            )
            if isinstance(self.forcebench_state, WallPivotState):
                terminal_metrics = {
                    "terminal_wall_pivot_theta_rad": (
                        self.forcebench_state.box_vertical_angle()
                    ),
                    "terminal_wall_pivot_gap_m": (
                        self.forcebench_state.box_wall_gap()
                    ),
                    "terminal_wall_pivot_box_y_m": (
                        self.forcebench_state.data.xpos[
                            :, self.forcebench_state.box_body_id, 1
                        ].abs()
                    ),
                    "terminal_wrist_force_n": torch.linalg.vector_norm(
                        self.forcebench_state.processed_wrist_wrench[:, :3],
                        dim=-1,
                    ),
                }
            else:
                self.extras["terminal_strict_success"] = (
                    self.forcebench_state.strict_success()[env_ids].clone()
                )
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
                }
            self.extras.update(
                {
                    key: value[env_ids].clone()
                    for key, value in terminal_metrics.items()
                }
            )
            if not isinstance(self.forcebench_state, WallPivotState):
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
            "reset_task": EventTermCfg(func=reset_single_arm_insert, mode="reset")
        },
        rewards={"task": RewardTermCfg(func=task_reward, weight=1.0)},
        terminations={
            # Factory-style rank-local synchronous episodes: the truly invalid
            # worlds terminate without value bootstrap, while healthy peers are
            # truncated and bootstrapped before the whole local batch resets.
            "invalid_physics": TerminationTermCfg(
                func=invalid_physics,
                time_out=False,
            ),
            "peer_invalid_time_out": TerminationTermCfg(
                func=peer_invalid_time_out,
                time_out=True,
            ),
            "time_out": TerminationTermCfg(
                func=synchronized_time_out,
                time_out=True,
            ),
        },
        metrics={
            "success": MetricsTermCfg(func=success_metric),
            "wrist_force": MetricsTermCfg(func=wrist_force_metric),
            "invalid_physics": MetricsTermCfg(func=invalid_metric),
            **{
                key: MetricsTermCfg(
                    func=reward_component_metric,
                    params={"key": key},
                )
                for key in REWARD_COMPONENT_KEYS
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


def make_wall_pivot_env_cfg(
    config: Mapping[str, Any],
    *,
    num_envs: int,
    seed: int,
) -> ManagerBasedRlEnvCfg:
    actor_group = ObservationGroupCfg(
        {"policy": ObservationTermCfg(func=actor_observation)},
        enable_corruption=False,
    )
    critic_group = ObservationGroupCfg(
        {"state": ObservationTermCfg(func=critic_observation)},
        enable_corruption=False,
    )
    max_steps = int(config["environment"].get("max_episode_steps", 900))
    return ManagerBasedRlEnvCfg(
        decimation=10,
        scene=SceneCfg(
            num_envs=num_envs,
            env_spacing=2.0,
            entities={
                "task": EntityCfg(
                    spec_fn=_wall_pivot_spec,
                    init_state=EntityCfg.InitialStateCfg(
                        pos=(-0.8, 0.0, 0.924),
                        joint_pos=None,
                    ),
                )
            },
        ),
        observations={"actor": actor_group, "critic": critic_group},
        actions={
            "cartesian_delta": WallPivotActionCfg(
                entity_name="task", task_config=config
            )
        },
        events={"reset_task": EventTermCfg(func=reset_wall_pivot, mode="reset")},
        rewards={"task": RewardTermCfg(func=task_reward, weight=1.0)},
        terminations={
            "invalid_physics": TerminationTermCfg(
                func=invalid_physics,
                time_out=False,
            ),
            "peer_invalid_time_out": TerminationTermCfg(
                func=peer_invalid_time_out,
                time_out=True,
            ),
            "time_out": TerminationTermCfg(
                func=synchronized_time_out,
                time_out=True,
            ),
        },
        metrics={
            "success": MetricsTermCfg(func=success_metric),
            "wrist_force": MetricsTermCfg(func=wrist_force_metric),
            "invalid_physics": MetricsTermCfg(func=invalid_metric),
            **{
                key: MetricsTermCfg(
                    func=reward_component_metric,
                    params={"key": key},
                )
                for key in wall_pivot_config.REWARD_COMPONENT_KEYS
            },
        },
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.WORLD,
            distance=1.5,
            elevation=-20.0,
            azimuth=135.0,
        ),
        sim=SimulationCfg(
            nconmax=256,
            njmax=2048,
            mujoco=MujocoCfg(
                timestep=0.002,
                integrator="euler",
                impratio=1.0,
                cone="pyramidal",
                jacobian="auto",
                solver="newton",
                iterations=100,
                tolerance=1.0e-8,
                ls_iterations=50,
                ls_tolerance=0.01,
                ccd_iterations=50,
            ),
        ),
        episode_length_s=max_steps * 0.02,
        is_finite_horizon=False,
        auto_reset=True,
        scale_rewards_by_dt=False,
        seed=seed,
    )
