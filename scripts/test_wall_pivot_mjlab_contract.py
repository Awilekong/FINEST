"""MJLab (GPU) contract/smoke test for the wall-pivot task.

Mirrors ``test_single_arm_insert_mjlab_contract.py`` but does not go through
``dexjoco.training.mjlab.config``'s product contract (wall_pivot has no such
layer -- see ``scripts/train_wall_pivot_mjlab.py``). Can only run where mjlab
+ CUDA are installed (the A100 server), not on the local dev machine.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))


_MJLAB_AVAILABLE = importlib.util.find_spec("mjlab") is not None


@pytest.fixture(scope="module")
def gpu_env():
    if not _MJLAB_AVAILABLE:
        pytest.skip("MJLab is not installed in the CPU environment")
    import torch

    device = os.environ.get("WALL_PIVOT_TEST_DEVICE")
    if device is None:
        if not torch.cuda.is_available():
            if torch.version.cuda is not None:
                pytest.fail(
                    "A CUDA-enabled PyTorch build is installed, but CUDA is "
                    "unavailable; check the NVIDIA driver/runtime compatibility"
                )
            pytest.skip("CUDA is required for the MJLab contract test")
        device = "cuda:0"
    from dexjoco.training.mjlab.wall_pivot_env import (
        WallPivotManagerBasedRlEnv,
        make_wall_pivot_env_cfg,
    )

    with initialize_config_dir(
        version_base="1.3",
        config_dir=str(ROOT / "configs" / "wall_pivot_mjlab"),
    ):
        source = compose(
            config_name="train",
            overrides=["runtime.gpu_ids=[0]", "runtime.num_envs=8"],
        )
    config = OmegaConf.to_container(source, resolve=True)
    env = WallPivotManagerBasedRlEnv(
        make_wall_pivot_env_cfg(config["environment"], num_envs=8, seed=7),
        device=device,
    )
    try:
        yield env
    finally:
        env.close()


def test_mjlab_reset_and_step_contract(gpu_env) -> None:
    import torch

    observations, _ = gpu_env.reset()
    assert observations["actor"].shape == (8, 40)
    assert observations["critic"].shape == (8, 40)
    assert torch.isfinite(observations["actor"]).all()
    assert torch.equal(observations["actor"], observations["critic"])

    actions = torch.zeros((8, 6), device=gpu_env.device)
    for _ in range(5):
        observations, rewards, terminated, truncated, _ = gpu_env.step(actions)
        assert torch.isfinite(observations["actor"]).all()
        assert torch.isfinite(observations["critic"]).all()
        assert torch.equal(observations["actor"], observations["critic"])
        assert bool(torch.isfinite(rewards).all())
        assert not bool(torch.any(terminated))
        assert not bool(torch.any(truncated))

    state = gpu_env.wall_pivot_state
    assert state.raw_wrist_wrench().shape == (8, 6)
    assert state.reward_components["reward_success"].shape == (8,)
    for key in (
        "reward_success",
        "reward_delta_theta",
        "reward_stage_bonus",
        "reward_effective_contact",
        "reward_wall_gap",
        "reward_reach",
        "reward_roll_yaw_smooth",
        "reward_force_limit",
        "reward_failure",
    ):
        assert torch.isfinite(state.reward_components[key]).all(), key


def test_wall_gap_and_contacts_are_finite_and_shaped(gpu_env) -> None:
    import torch

    gpu_env.reset()
    state = gpu_env.wall_pivot_state
    assert state.wall_gap().shape == (8,)
    assert torch.isfinite(state.wall_gap()).all()
    for flag in (state.table_contact(), state.wall_contact(), state.hand_contact(), state.finger_contact()):
        assert flag.shape == (8,)
        assert flag.dtype == torch.bool


def test_timeout_exposes_terminal_observation(gpu_env) -> None:
    import torch

    gpu_env.reset()
    gpu_env.episode_length_buf[:] = gpu_env.max_episode_length - 1
    observations, rewards, terminated, truncated, extras = gpu_env.step(
        torch.zeros((gpu_env.num_envs, 6), device=gpu_env.device)
    )

    assert bool(torch.all(truncated))
    assert not bool(torch.any(terminated))
    assert extras["terminal_env_ids"].tolist() == list(range(gpu_env.num_envs))
    terminal = extras["terminal_observation"]
    assert terminal["actor"].shape == (gpu_env.num_envs, 40)
    assert terminal["critic"].shape == (gpu_env.num_envs, 40)
    assert torch.isfinite(terminal["actor"]).all()
    assert torch.equal(terminal["actor"], terminal["critic"])
    assert extras["terminal_success"].shape == (gpu_env.num_envs,)
    assert extras["terminal_invalid_physics"].shape == (gpu_env.num_envs,)
    assert all(torch.isfinite(value).all() for value in observations.values())
    assert bool(torch.isfinite(rewards).all())


def test_gpu_model_uses_configured_physics(gpu_env) -> None:
    import torch

    gpu_env.reset()
    state = gpu_env.wall_pivot_state
    model = state.gpu_model
    env_ids = state.all_env_ids
    finger_ids = state.finger_geom_ids

    # Mass / friction may be randomised per environment (domain randomisation),
    # so assert they land inside the configured range -- and that the per-env
    # inertia stays consistent with that env's own mass -- rather than pinning
    # a single nominal value.
    def _range(name: str, nominal: float) -> tuple[float, float]:
        cfg = state.rnd.get(name)
        if cfg is None or not bool(cfg.get("enabled", True)):
            return (nominal, nominal)
        return (float(cfg["low"]), float(cfg["high"]))

    lo, hi = _range("box_mass_scale", float(state.physics_cfg["box_mass_scale"]))
    mass = model.body_mass[env_ids, state.box_body_id]
    assert bool(
        torch.all(mass >= state.box_mass_xml * lo - 1e-6)
        and torch.all(mass <= state.box_mass_xml * hi + 1e-6)
    )
    # inertia must scale with the SAME per-env factor as the mass
    scale = (mass / state.box_mass_xml).unsqueeze(-1)
    assert torch.allclose(
        model.body_inertia[env_ids, state.box_body_id],
        state.box_inertia_xml.unsqueeze(0) * scale,
        atol=1e-6,
    )
    lo, hi = _range("finger_friction", float(state.physics_cfg["finger_friction"]))
    ff = model.geom_friction[env_ids[:, None], finger_ids[None, :], 0]
    assert bool(torch.all(ff >= lo - 1e-6) and torch.all(ff <= hi + 1e-6))
    assert torch.allclose(
        model.geom_solref[env_ids[:, None], finger_ids[None, :], :2],
        torch.tensor(
            state.physics_cfg["finger_contact_solref"],
            device=state.device,
        ).expand(gpu_env.num_envs, len(finger_ids), -1),
    )
    assert bool(torch.all(model.geom_priority[finger_ids] == 1))
    gripper = state.gripper_ctrl_id
    assert bool(torch.all(model.actuator_gainprm[env_ids, gripper, 0] == 7500.0))
    assert bool(
        torch.all(
            model.actuator_forcerange[env_ids, gripper]
            == torch.tensor((-40.0, 40.0), device=state.device)
        )
    )


def test_post_step_preparation_is_idempotent(gpu_env) -> None:
    import torch

    state = gpu_env.wall_pivot_state
    saved_sensordata = state.data.sensordata.clone()
    saved_tare = state.wrist_wrench_tare.clone()
    saved_processed = state.processed_wrist_wrench.clone()
    saved_prepared_step = state._prepared_step
    try:
        state.wrist_wrench_tare.zero_()
        state.processed_wrist_wrench.zero_()
        state.data.sensordata[:, state.wrist_force_slice] = 4.0
        state.data.sensordata[:, state.wrist_torque_slice] = 0.0
        state._prepared_step = -1

        state.prepare_post_step()
        first = state.processed_wrist_wrench.clone()
        state.prepare_post_step()
        state.actor_observation()
        state.critic_observation()

        assert torch.allclose(
            first[:, :3],
            torch.ones_like(first[:, :3]),
        )
        assert torch.equal(state.processed_wrist_wrench, first)
    finally:
        state.data.sensordata[:] = saved_sensordata
        state.wrist_wrench_tare[:] = saved_tare
        state.processed_wrist_wrench[:] = saved_processed
        state._prepared_step = saved_prepared_step


def test_invalid_physics_rejects_nonfinite_state(gpu_env) -> None:
    state = gpu_env.wall_pivot_state
    saved_qacc = state.data.qacc.clone()
    saved_step = state._invalid_physics_step
    saved_mask = state._invalid_physics_mask.clone()
    saved_failure_hits = state.failure_hits.clone()
    saved_success_threshold = state.reward_cfg.get("success_theta_deg")
    try:
        state.data.qacc[0, state.box_qvel_adr] = float("nan")
        state._invalid_physics_step = -1
        assert bool(state.invalid_physics()[0])
        state.failure_hits.zero_()
        state.reward_cfg["success_theta_deg"] = -1.0
        state.reward()
        assert float(state.reward_components["reward_failure"][0]) == -20.0
        state.reward()
        assert float(state.reward_components["reward_failure"][0]) == 0.0
    finally:
        state.data.qacc[:] = saved_qacc
        state._invalid_physics_step = saved_step
        state._invalid_physics_mask[:] = saved_mask
        state.failure_hits[:] = saved_failure_hits
        if saved_success_threshold is None:
            state.reward_cfg.pop("success_theta_deg", None)
        else:
            state.reward_cfg["success_theta_deg"] = saved_success_threshold


def test_reset_randomization_helpers_respect_disabled_and_yaw_extent(gpu_env) -> None:
    import torch

    state = gpu_env.wall_pivot_state
    previous = state.rnd.get("box_y")
    try:
        state.rnd["box_y"] = {
            "enabled": False,
            "low": -1.0,
            "high": 1.0,
        }
        sampled = state._sample_randomization(
            "box_y",
            {"enabled": True, "low": -0.08, "high": 0.08},
            (gpu_env.num_envs,),
        )
        assert torch.equal(sampled, torch.zeros_like(sampled))
    finally:
        if previous is None:
            state.rnd.pop("box_y", None)
        else:
            state.rnd["box_y"] = previous

    yaw = torch.tensor((0.0, 0.087), device=state.device)
    extent_x, extent_z = state._lying_box_extents(yaw)
    expected_x = (
        yaw.sin().abs() * state.box_half[1]
        + yaw.cos().abs() * state.box_half[2]
    )
    assert torch.allclose(extent_x, expected_x)
    assert float(extent_x[1]) > float(state.box_half[2])
    assert torch.allclose(extent_z, state.box_half[0].expand_as(extent_z))


def test_contact_reduction_does_not_leak_between_worlds(gpu_env) -> None:
    import torch

    from dexjoco.training.mjlab.wall_pivot_state import _TABLE_TOP_Z

    gpu_env.reset()
    state = gpu_env.wall_pivot_state
    adr = state.box_qpos_adr

    pos = torch.zeros(gpu_env.num_envs, 3, device=state.device)
    pos[:, 0] = state.wall_face_x - 0.25
    pos[:, 2] = _TABLE_TOP_Z + 0.50
    pos[0, 0] = state.wall_face_x - state.box_half[0] + 0.001
    pos[0, 2] = _TABLE_TOP_Z + state.box_half[2] - 0.001
    quat = torch.zeros(gpu_env.num_envs, 4, device=state.device)
    quat[:, 0] = 1.0

    state.data.qpos[:, adr : adr + 3] = pos
    state.data.qpos[:, adr + 3 : adr + 7] = quat
    state.data.qvel[:, state.box_qvel_adr : state.box_qvel_adr + 6] = 0.0
    # This test teleports qpos outside the normal reset path. Clear Warp's
    # broadphase/contact cache before advancing physics so the old reset
    # contacts are not reused.
    state.data.contact.clear_cache()
    state.apply_control(reset_controller=True)
    gpu_env.sim.step()
    gpu_env.sim.forward()

    table = state.table_contact()
    wall = state.wall_contact()
    assert bool(table[0]) and not bool(torch.any(table[1:]))
    assert bool(wall[0]) and not bool(torch.any(wall[1:]))


def test_success_when_box_upright_against_wall_and_table(gpu_env) -> None:
    """Drive the box into a known upright, wall+table-touching pose and check
    the batched contact-mask success() logic (the riskiest new code) agrees
    with the CPU env's semantics: tilt within 5 deg of 90 (85~95; 0 = flat)
    and both contacts present."""
    import torch

    from dexjoco.training.mjlab.wall_pivot_state import _TABLE_TOP_Z

    gpu_env.reset()
    state = gpu_env.wall_pivot_state
    n = gpu_env.num_envs

    box_half = state.box_half.cpu().tolist()  # (0.08, 0.04, 0.15)
    # Push 1mm into both the wall and the table so the contact is unambiguous
    # (an exactly-flush pose sits right at the solver's contact margin).
    upright_x = state.wall_face_x - box_half[0] + 0.001
    upright_z = _TABLE_TOP_Z + box_half[2] - 0.001

    pos = torch.zeros(n, 3, device=state.device)
    pos[:, 0] = upright_x
    pos[:, 2] = upright_z
    quat = torch.zeros(n, 4, device=state.device)
    quat[:, 0] = 1.0  # identity: local z axis (long axis) already points +world z

    adr = state.box_qpos_adr
    state.data.qpos[:, adr : adr + 3] = pos
    state.data.qpos[:, adr + 3 : adr + 7] = quat
    state.data.qvel[:, state.box_qvel_adr : state.box_qvel_adr + 6] = 0.0
    gpu_env.sim.forward()

    theta_deg = torch.rad2deg(state._box_theta())  # 0 = flat, 90 = upright
    assert bool(torch.all((theta_deg - 90.0).abs() < 5.0))
    assert bool(torch.all(state.table_contact()))
    assert bool(torch.all(state.wall_contact()))
    assert bool(torch.all(state.success()))

    state.success_hits.zero_()
    state.failure_hits.zero_()
    state.stage_hits.fill_(True)
    state.prev_theta[:] = state._box_theta()
    state.reward()
    first_success_reward = state.reward_components["reward_success"].clone()
    state.reward()
    second_success_reward = state.reward_components["reward_success"].clone()
    assert bool(torch.all(first_success_reward == 100.0))
    assert bool(torch.all(second_success_reward == 0.0))


def test_directed_theta_distinguishes_pivot_path_from_ladder(gpu_env) -> None:
    """Two poses that both sit 45 deg above the table must read DIFFERENTLY:
    the true mid-pivot pose (bottom edge at the wall-bottom corner, far end
    lifted, long axis upper end on the ARM side) reads theta ~ 45; its mirror
    image (top edge against the wall like a ladder, upper end on the WALL
    side) reads theta ~ 135 and must fall outside the 85~95 success window.
    The old |90 - angle_from_up| convention folded both onto 45, which let
    ladder-lean reset starts pose as mid-pivot progress."""
    import math

    import torch

    from dexjoco.training.mjlab.wall_pivot_state import _TABLE_TOP_Z

    gpu_env.reset()
    state = gpu_env.wall_pivot_state
    n = gpu_env.num_envs
    adr = state.box_qpos_adr

    half = n // 2
    c, s = math.cos(math.pi / 8), math.sin(math.pi / 8)  # Ry(45 deg) quat
    pos = torch.zeros(n, 3, device=state.device)
    pos[:, 0] = state.wall_face_x - 0.15
    pos[:, 2] = _TABLE_TOP_Z + 0.25  # in the air; only the angle matters here
    quat = torch.zeros(n, 4, device=state.device)
    quat[:half, 0] = c
    quat[:half, 2] = -s  # Ry(-45): body z -> (-sin45, 0, cos45), far end up
    quat[half:, 0] = c
    quat[half:, 2] = s  # Ry(+45): body z -> (+sin45, 0, cos45), ladder lean

    state.data.qpos[:, adr : adr + 3] = pos
    state.data.qpos[:, adr + 3 : adr + 7] = quat
    state.data.qvel[:, state.box_qvel_adr : state.box_qvel_adr + 6] = 0.0
    gpu_env.sim.forward()

    theta_deg = torch.rad2deg(state._box_theta())
    assert bool(torch.all((theta_deg[:half] - 45.0).abs() < 1.0))
    assert bool(torch.all((theta_deg[half:] - 135.0).abs() < 1.0))
    assert bool(torch.all((theta_deg - 90.0).abs() > 5.0))

    # Reward shaping must only pay the real pivot path: the 45 deg mid-pivot
    # envs earn dense tilt/stage credit, the 135 deg ladder envs earn ZERO.
    state.prev_theta[:] = state._box_theta()
    state.reward()
    tilt_progress = state.reward_components["reward_tilt_progress"]
    assert bool(torch.all(tilt_progress[:half] > 0.7))  # 45 deg ~ 0.785 rad
    assert bool(torch.all(tilt_progress[half:] < 1.0e-5))
    assert bool(torch.all(state.reward_components["reward_stage_bonus"][half:] == 0.0))
