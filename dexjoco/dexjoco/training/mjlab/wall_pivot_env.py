"""MJLab (MuJoCo-Warp GPU) environment config for the wall-pivot task."""

from __future__ import annotations

import os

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
from mjlab.managers.event_manager import EventTermCfg, RecomputeLevel, requires_model_fields
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer import ViewerConfig

from dexjoco.training.mjlab.wall_pivot_state import WallPivotState, PANDA_HOME

_XML_PATH = Path(__file__).resolve().parents[2] / "sim" / "envs" / "xmls" / "arena_wall_pivot.xml"


def _wall_pivot_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(_XML_PATH))
    # MuJoCo Warp does not implement the CPU XML's noslip pass.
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
        env.wall_pivot_state = WallPivotState(env, cfg.task_config)
        self.state: WallPivotState = env.wall_pivot_state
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
    "geom_friction",
    "geom_solref",
    "geom_solimp",
    "actuator_gainprm",
    "actuator_biasprm",
    "actuator_forcerange",
    recompute=RecomputeLevel.set_const,
)
def reset_wall_pivot(env: Any, env_ids: torch.Tensor) -> None:
    env.wall_pivot_state.reset(env_ids)


def actor_observation(env: Any) -> torch.Tensor:
    return env.wall_pivot_state.actor_observation()


def critic_observation(env: Any) -> torch.Tensor:
    return env.wall_pivot_state.critic_observation()


def task_reward(env: Any) -> torch.Tensor:
    return env.wall_pivot_state.reward()


def invalid_physics(env: Any) -> torch.Tensor:
    return env.wall_pivot_state.invalid_physics()


def hand_contact_metric(env: Any) -> torch.Tensor:
    return env.wall_pivot_state.hand_contact().float()


def palm_disqualified_metric(env: Any) -> torch.Tensor:
    """Fraction of episodes disqualified so far for palm (non-finger) contact."""
    return env.wall_pivot_state.palm_used.float()


def peer_invalid_time_out(env: Any) -> torch.Tensor:
    invalid = invalid_physics(env)
    return torch.any(invalid).expand_as(invalid) & ~invalid


def synchronized_time_out(env: Any) -> torch.Tensor:
    return time_out(env) & ~invalid_physics(env)


def success_metric(env: Any) -> torch.Tensor:
    return env.wall_pivot_state.success().float()


class WallPivotManagerBasedRlEnv(ManagerBasedRlEnv):
    def render_camera(self, camera: str) -> np.ndarray:
        """Render one named MuJoCo camera from the selected GPU world."""
        if self.render_mode != "rgb_array" or self._offline_renderer is None:
            raise RuntimeError("Named-camera rendering requires render_mode='rgb_array'")
        available = [
            self.sim.mj_model.camera(index).name
            for index in range(self.sim.mj_model.ncam)
        ]
        if camera not in available:
            matches = [
                name
                for name in available
                if name is not None and name.rsplit("/", 1)[-1] == camera
            ]
            if len(matches) != 1:
                raise KeyError(f"Camera {camera!r} not found; available={available}")
            camera = matches[0]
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
        ):
            self.extras.pop(key, None)
        return super().step(action)

    def _reset_idx(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        else:
            env_ids = env_ids.to(device=self.device, dtype=torch.long)
        expected = torch.arange(
            self.num_envs,
            device=self.device,
            dtype=torch.long,
        )
        if len(env_ids) != self.num_envs or not torch.equal(
            torch.sort(env_ids).values,
            expected,
        ):
            raise RuntimeError(
                "Wall-pivot MJLab reset must include every rank-local environment"
            )
        if (
            len(env_ids) > 0
            and int(self.common_step_counter) > 0
            and hasattr(self, "wall_pivot_state")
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
                self.wall_pivot_state.success()[env_ids].clone()
            )
            self.extras["terminal_invalid_physics"] = (
                self.wall_pivot_state.invalid_physics()[env_ids].clone()
            )
        super()._reset_idx(env_ids)


def make_wall_pivot_env_cfg(config: Mapping[str, Any], *, num_envs: int, seed: int) -> ManagerBasedRlEnvCfg:
    actor_group = ObservationGroupCfg({"policy": ObservationTermCfg(func=actor_observation)}, enable_corruption=False)
    critic_group = ObservationGroupCfg({"state": ObservationTermCfg(func=critic_observation)}, enable_corruption=False)
    return ManagerBasedRlEnvCfg(
        decimation=10,
        scene=SceneCfg(
            num_envs=num_envs,
            env_spacing=2.0,
            entities={
                "task": EntityCfg(
                    spec_fn=_wall_pivot_spec,
                    init_state=EntityCfg.InitialStateCfg(pos=(-0.8, 0.0, 0.924), joint_pos=None),
                )
            },
        ),
        observations={"actor": actor_group, "critic": critic_group},
        actions={"cartesian_delta": WallPivotActionCfg(entity_name="task", task_config=config)},
        events={"reset_task": EventTermCfg(func=reset_wall_pivot, mode="reset")},
        rewards={"task": RewardTermCfg(func=task_reward, weight=1.0)},
        terminations={
            # Rank-local synchronous episodes (matching single_arm_insert's
            # env.py): only genuinely invalid physics ends an episode early.
            # Success and recoverable hand-contact failures remain semantic
            # events with one-shot rewards/penalties so the rank-local recurrent
            # rollout stays synchronized.
            "invalid_physics": TerminationTermCfg(func=invalid_physics, time_out=False),
            "peer_invalid_time_out": TerminationTermCfg(func=peer_invalid_time_out, time_out=True),
            "time_out": TerminationTermCfg(func=synchronized_time_out, time_out=True),
        },
        metrics={
            "success": MetricsTermCfg(func=success_metric),
            "hand_contact": MetricsTermCfg(func=hand_contact_metric),
            "palm_disqualified": MetricsTermCfg(func=palm_disqualified_metric),
        },
        viewer=ViewerConfig(origin_type=ViewerConfig.OriginType.WORLD, distance=1.5, elevation=-20.0, azimuth=135.0),
        sim=SimulationCfg(
            # Per-world contact/constraint capacity. Overridable so the
            # env-count ceiling can be probed: >256 envs currently dies with a
            # CUDA illegal access during setup, and these buffers are the first
            # thing to rule out.
            nconmax=int(os.environ.get("WALL_PIVOT_NCONMAX", "256")),
            njmax=int(os.environ.get("WALL_PIVOT_NJMAX", "2048")),
            mujoco=MujocoCfg(
                timestep=0.002, integrator="euler", impratio=1.0, cone="pyramidal",
                jacobian="auto", solver="newton", iterations=100, tolerance=1.0e-8,
                ls_iterations=50, ls_tolerance=0.01, ccd_iterations=50,
            ),
        ),
        episode_length_s=10.0,
        is_finite_horizon=False,
        auto_reset=True,
        scale_rewards_by_dt=False,
        seed=seed,
    )
