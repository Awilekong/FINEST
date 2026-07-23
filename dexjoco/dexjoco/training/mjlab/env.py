from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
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

from dexjoco.training.mjlab.state import SingleArmInsertState


_XML_PATH = (
    Path(__file__).resolve().parents[2]
    / "sim"
    / "envs"
    / "xmls"
    / "arena_insertjoco_single.xml"
)

FORCEBENCH_STEP_METRICS_KEY = "forcebench_step_metrics"
FORCEBENCH_DIAGNOSTIC_METRICS_KEY = "forcebench_diagnostic_metrics"
REWARD_COMPONENT_KEYS = (
    "reward_xy",
    "reward_z",
    "reward_action",
    "reward_action_gradient",
    "reward_engage_half",
    "reward_engage",
    "reward_success",
    "reward_force_limit",
)
INVALID_REASON_METRIC_KEYS = (
    "invalid_non_finite_state",
    "invalid_non_finite_reward",
    "invalid_non_finite_qacc",
    "invalid_qacc_limit",
    "invalid_finger_peg_penetration",
    "invalid_peg_socket_penetration",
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


def _task_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(_XML_PATH))
    # MuJoCo Warp initializes static geom transforms once when the GPU model is
    # created.  Runtime writes to model.body_pos/body_quat therefore move the
    # rendered body without moving its collision geometry.  The socket and
    # height-randomized table are fixed-base kinematic props, so model them as
    # mocap bodies and randomize their per-world mjData poses instead.
    for body_name in ("industreal_tray_insert_round_peg_8mm", "table"):
        spec.body(body_name).mocap = True
    # MuJoCo Warp does not implement the CPU XML's noslip pass.  Make the
    # task-contract override explicit before MJLab attaches the Entity, instead
    # of relying on its parent-option conflict policy.
    spec.option.noslip_iterations = 0
    spec.option.noslip_tolerance = 1.0e-6
    return spec


@dataclass(kw_only=True)
class SingleArmInsertActionCfg(ActionTermCfg):
    task_config: Mapping[str, Any]
    # Overridable so other single-arm tasks (e.g. gear assembly) that reuse
    # this action term's process/apply/reset plumbing can plug in their own
    # state subclass without duplicating this class.
    state_cls: type = SingleArmInsertState

    def build(self, env: Any) -> "SingleArmInsertAction":
        return SingleArmInsertAction(self, env)


class SingleArmInsertAction(ActionTerm):
    cfg: SingleArmInsertActionCfg

    def __init__(self, cfg: SingleArmInsertActionCfg, env: Any):
        super().__init__(cfg, env)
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
            "terminal_invalid_physics",
            "terminal_invalid_reason_code",
        ):
            self.extras.pop(key, None)
        result = super().step(action)
        # CPU/SB3 averages these values over every environment step in the
        # rollout. MetricsManager only emits episode means during reset.
        self.extras[FORCEBENCH_STEP_METRICS_KEY] = {
            key: self.forcebench_state.reward_components[key]
            for key in REWARD_COMPONENT_KEYS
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
                len(INVALID_REASON_METRIC_KEYS), device=self.device
            )
        else:
            invalid_reason_counts = torch.stack(
                [
                    torch.count_nonzero(terminal_reason == code).to(
                        torch.float32
                    )
                    for code in range(1, len(INVALID_REASON_METRIC_KEYS) + 1)
                ]
            )
        self.extras[FORCEBENCH_DIAGNOSTIC_METRICS_KEY] = {
            "actual_invalid_envs": actual_invalid,
            "batch_emergency_resets": batch_emergency,
            "peer_truncations": peer_truncations,
            "reset_invariant_violations": torch.zeros((), device=self.device),
            **{
                key: count
                for key, count in zip(
                    INVALID_REASON_METRIC_KEYS,
                    invalid_reason_counts,
                    strict=True,
                )
            },
        }
        return result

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
    return ManagerBasedRlEnvCfg(
        decimation=10,
        scene=SceneCfg(
            num_envs=num_envs,
            env_spacing=2.0,
            entities={
                "task": EntityCfg(
                    spec_fn=_task_spec,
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
                entity_name="task", task_config=config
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
        episode_length_s=10.0,
        is_finite_horizon=False,
        auto_reset=True,
        scale_rewards_by_dt=False,
        seed=seed,
    )
