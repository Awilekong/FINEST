from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


_MJLAB_AVAILABLE = importlib.util.find_spec("mjlab") is not None


@pytest.fixture(scope="module")
def gpu_env():
    if not _MJLAB_AVAILABLE:
        pytest.skip("MJLab is not installed in the CPU environment")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the MJLab contract test")
    from envs.rl.mjlab.env import (
        ForceBenchManagerBasedRlEnv,
        make_single_arm_insert_env_cfg,
    )
    from envs.rl.mjlab.config import resolved_config, task_config
    from envs.rl.common.profile import compose_profile

    _, source = compose_profile(
        ROOT / "config/regular_insert/mjlab/default/train.yaml",
        overrides=["runtime.gpu_ids=[0]", "runtime.num_envs=256"],
    )
    config = resolved_config(source, mode="train")
    from mjlab.utils.torch import configure_torch_backends

    # Exercise the stock worker's reduced-precision default before constructing
    # the environment. The physics/controller contract must override it.
    configure_torch_backends(allow_tf32=True)
    env = ForceBenchManagerBasedRlEnv(
        make_single_arm_insert_env_cfg(task_config(config), num_envs=8, seed=7),
        device="cuda:0",
    )
    try:
        yield env
    finally:
        env.close()


@pytest.fixture()
def independent_gpu_env():
    if not _MJLAB_AVAILABLE:
        pytest.skip("MJLab is not installed in the CPU environment")
    import torch
    from omegaconf import OmegaConf

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the MJLab contract test")
    from envs.rl.common.profile import compose_profile
    from envs.rl.mjlab.config import resolved_config, task_config
    from envs.rl.mjlab.env import (
        ForceBenchManagerBasedRlEnv,
        make_single_arm_insert_env_cfg,
    )

    _, source = compose_profile(
        ROOT / "config/regular_insert/mjlab/default/train.yaml",
        overrides=["runtime.gpu_ids=[0]", "runtime.num_envs=256"],
    )
    OmegaConf.update(
        source,
        "environment.reset_mode",
        "independent",
        force_add=True,
    )
    config = resolved_config(source, mode="train")
    env = ForceBenchManagerBasedRlEnv(
        make_single_arm_insert_env_cfg(task_config(config), num_envs=8, seed=7),
        device="cuda:0",
    )
    try:
        yield env
    finally:
        env.close()


def test_mjlab_reset_and_step_contract(gpu_env) -> None:
    import torch

    assert torch.backends.cuda.matmul.fp32_precision == "ieee"
    observations, _ = gpu_env.reset()
    state = gpu_env.forcebench_state
    assert observations["actor"].shape == (8, 27)
    assert observations["critic"].shape == (8, 71)
    assert all(torch.isfinite(value).all() for value in observations.values())
    assert bool(torch.all(state.ik_solved))
    assert (
        float(
            torch.linalg.vector_norm(
                state.target_pos - state.data.site_xpos[:, state.pinch_site_id], dim=-1
            ).max()
        )
        < 2.0e-3
    )
    reset_rejections = float(state.reset_invariant_violations)

    actions = torch.zeros((8, 6), device=gpu_env.device)
    for step in range(3):
        observations, rewards, terminated, truncated, extras = gpu_env.step(actions)
        assert all(torch.isfinite(value).all() for value in observations.values())
        assert bool(torch.isfinite(rewards).all())
        assert not bool(torch.any(terminated))
        assert not bool(torch.any(truncated))
        reported = float(
            extras["forcebench_diagnostic_metrics"]["reset_invariant_violations"]
        )
        assert reported == pytest.approx(reset_rejections if step == 0 else 0.0)
    assert state.raw_wrist_wrench().shape == (8, 6)
    assert float(state.raw_wrist_wrench().abs().max()) > 1.0
    assert float(state.processed_wrist_wrench.abs().max()) > 1.0e-7


def test_mjlab_imitation_action_bypasses_rl_clipping_and_ema(gpu_env) -> None:
    import torch

    gpu_env.reset()
    state = gpu_env.forcebench_state
    before = state.actions.clone()
    action = torch.tensor(
        [[1.25, -1.1, 0.3, 0.0, 0.0, 1.4]],
        device=gpu_env.device,
    ).repeat(gpu_env.num_envs, 1)

    gpu_env.step_imitation_action(action)

    torch.testing.assert_close(state.prev_actions, before)
    torch.testing.assert_close(state.actions, action)


def test_mjlab_imitation_action_can_restore_clamp_and_workspace_bound(gpu_env) -> None:
    import torch

    gpu_env.reset()
    state = gpu_env.forcebench_state
    action = torch.tensor(
        [[1.25, -1.1, 0.3, 0.0, 0.0, 1.4]],
        device=gpu_env.device,
    ).repeat(gpu_env.num_envs, 1)

    state.process_imitation_action(action, clamp_and_bound=True)

    torch.testing.assert_close(state.actions, action.clamp(-1.0, 1.0))
    observed_socket = state.fixed_pos_obs_frame + state.fixed_pos_obs_noise
    assert bool(
        torch.all(
            torch.abs(state.target_pos - observed_socket)
            <= state.pos_action_bounds + 1.0e-6
        )
    )


def test_mjlab_benchmark_info_exposes_canonical_evaluation_metrics(gpu_env) -> None:
    import torch

    from benchmark.mjlab_runtime import MjlabBenchmarkEnvironment

    gpu_env.reset()
    benchmark_env = MjlabBenchmarkEnvironment(gpu_env, camera_keys=())
    terminated = torch.zeros(
        gpu_env.num_envs,
        device=gpu_env.device,
        dtype=torch.bool,
    )
    info = benchmark_env._info(
        {},
        terminated=terminated,
        truncated=terminated,
    )

    metrics = info["benchmark_metrics"]
    assert set(metrics) == {
        "wrist_force_n",
        "wrist_torque_nm",
        "alignment_error_m",
        "remaining_depth_m",
        "insertion_progress_fraction",
        "yaw_error_deg",
        "conditions",
    }
    assert metrics["wrist_force_n"] >= 0.0
    assert metrics["wrist_torque_nm"] >= 0.0
    assert set(metrics["conditions"]) == {
        "xy_aligned",
        "depth_reached",
        "phase_aligned",
        "task_geometry_valid",
    }


def test_randomized_mocap_props_keep_gpu_collision_geometry_in_sync(gpu_env) -> None:
    import mujoco
    import torch

    gpu_env.reset()
    state = gpu_env.forcebench_state
    assert state.socket_mocap_id >= 0
    assert state.table_mocap_id >= 0

    torch.testing.assert_close(
        state.data.mocap_pos[:, state.socket_mocap_id],
        state.data.xpos[:, state.socket_body_id],
    )
    torch.testing.assert_close(
        state.data.mocap_pos[:, state.table_mocap_id],
        state.data.xpos[:, state.table_body_id],
    )
    torch.testing.assert_close(
        state.gpu_model.body_pos[:, state.socket_body_id],
        state.socket_pos0.unsqueeze(0),
    )
    torch.testing.assert_close(
        state.gpu_model.body_pos[:, state.table_body_id],
        state.table_pos0.unsqueeze(0),
    )

    # Reproduce the pose that previously passed through a randomized socket:
    # the peg center is 1.64 mm off-axis while radial clearance is only 0.8 mm.
    local_delta = torch.tensor([0.0, 0.00164, 0.00122], device=state.device).expand(
        gpu_env.num_envs, -1
    )
    socket_rot = state.data.xmat[:, state.socket_body_id]
    peg_pos = state.data.xpos[:, state.socket_body_id] + torch.bmm(
        socket_rot, local_delta.unsqueeze(-1)
    ).squeeze(-1)
    state.data.qpos[:, state.peg_qpos_adr : state.peg_qpos_adr + 3] = peg_pos
    state.data.qpos[:, state.peg_qpos_adr + 3 : state.peg_qpos_adr + 7] = (
        state.data.xquat[:, state.socket_body_id]
    )
    state.data.qvel[:, state.peg_qvel_adr : state.peg_qvel_adr + 6] = 0.0
    gpu_env.sim.forward()

    assert bool(torch.all(state.success()))
    penetration = state.max_penetration(state._peg_geom_mask, state._socket_geom_mask)
    assert float(penetration.min()) > 5.0e-4

    # The table is randomized through the same supported mocap path.  Put the
    # peg cylinder 1 mm into its top surface and require contact in every world.
    gpu_env.reset()
    table_geom_id = state._id(mujoco.mjtObj.mjOBJ_GEOM, "table_collision")
    table_mask = torch.as_tensor(
        [int(body_id) == state.table_body_id for body_id in state.model.geom_bodyid],
        device=state.device,
        dtype=torch.bool,
    )
    table_center = state.data.geom_xpos[:, table_geom_id]
    table_half_height = state.gpu_model.geom_size[:, table_geom_id, 2]
    peg_pos = table_center.clone()
    peg_pos[:, 2] += table_half_height - 0.0045 - 0.001
    state.data.qpos[:, state.peg_qpos_adr : state.peg_qpos_adr + 3] = peg_pos
    state.data.qpos[:, state.peg_qpos_adr + 3 : state.peg_qpos_adr + 7] = torch.tensor(
        [1.0, 0.0, 0.0, 0.0], device=state.device
    )
    state.data.qvel[:, state.peg_qvel_adr : state.peg_qvel_adr + 6] = 0.0
    gpu_env.sim.forward()
    table_penetration = state.max_penetration(state._peg_geom_mask, table_mask)
    assert float(table_penetration.min()) > 5.0e-4


def test_mjlab_timeout_exposes_terminal_metrics(gpu_env) -> None:
    import torch

    gpu_env.reset()
    gpu_env.episode_length_buf[:] = gpu_env.max_episode_length - 1
    observations, rewards, terminated, truncated, extras = gpu_env.step(
        torch.zeros((8, 6), device=gpu_env.device)
    )

    assert bool(torch.all(truncated))
    assert not bool(torch.any(terminated))
    assert extras["terminal_env_ids"].tolist() == list(range(8))
    assert extras["terminal_success"].shape == (8,)
    assert extras["terminal_strict_success"].shape == (8,)
    assert extras["terminal_connector_yaw_error_rad"].shape == (8,)
    assert extras["terminal_phase_error_rad"].shape == (8,)
    assert extras["terminal_peg_socket_penetration_m"].shape == (8,)
    assert extras["terminal_root_to_socket_xy_m"].shape == (8,)
    assert extras["terminal_root_to_socket_z_m"].shape == (8,)
    assert extras["terminal_tip_to_socket_xy_m"].shape == (8,)
    assert extras["terminal_tip_to_socket_z_m"].shape == (8,)
    assert extras["terminal_invalid_physics"].shape == (8,)
    assert extras["terminal_invalid_reason_code"].shape == (8,)
    assert all(torch.isfinite(value).all() for value in observations.values())
    assert bool(torch.isfinite(rewards).all())


def test_mjlab_rejects_partial_reset(gpu_env) -> None:
    import torch

    gpu_env.reset()
    with pytest.raises(RuntimeError, match="every rank-local"):
        gpu_env.reset(env_ids=torch.tensor([0, 2, 5], device=gpu_env.device))


def test_mjlab_invalid_world_resets_rank_local_batch(gpu_env) -> None:
    import torch

    gpu_env.reset()
    state = gpu_env.forcebench_state
    invalid = torch.zeros(gpu_env.num_envs, device=gpu_env.device, dtype=torch.bool)
    invalid[0] = True
    original_invalid_physics = state.invalid_physics

    def invalid_qacc_limit():
        state.invalid_reason_code[:] = 0
        state.invalid_reason_code[0] = 4
        return invalid

    state.invalid_physics = invalid_qacc_limit
    try:
        _, _, terminated, truncated, extras = gpu_env.step(
            torch.zeros((gpu_env.num_envs, 6), device=gpu_env.device)
        )
    finally:
        state.invalid_physics = original_invalid_physics

    assert terminated.tolist() == [
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ]
    assert truncated.tolist() == [False, True, True, True, True, True, True, True]
    assert extras["terminal_env_ids"].tolist() == list(range(gpu_env.num_envs))
    assert extras["terminal_invalid_physics"].tolist() == invalid.tolist()
    assert extras["terminal_invalid_reason_code"].tolist() == [4] + [0] * 7
    diagnostics = extras["forcebench_diagnostic_metrics"]
    assert diagnostics["actual_invalid_envs"].item() == 1
    assert diagnostics["batch_emergency_resets"].item() == 1
    assert diagnostics["peer_truncations"].item() == gpu_env.num_envs - 1
    assert diagnostics["invalid_qacc_limit"].item() == 1
    assert gpu_env.episode_length_buf.tolist() == [0] * gpu_env.num_envs


def test_mjlab_independent_reset_preserves_healthy_worlds(independent_gpu_env) -> None:
    import torch

    env = independent_gpu_env
    env.reset()
    state = env.forcebench_state
    invalid = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    invalid[0] = True
    original_invalid_physics = state.invalid_physics
    original_reset = state.reset
    audited = {"called": False}

    def invalid_qacc_limit():
        state.invalid_reason_code[:] = 0
        state.invalid_reason_code[0] = 4
        return invalid

    def audited_reset(env_ids):
        healthy = torch.arange(1, env.num_envs, device=env.device)
        before = {
            name: getattr(state.data, name)[healthy].clone()
            for name in (
                "time",
                "qpos",
                "qvel",
                "qacc_warmstart",
                "ctrl",
                "mocap_pos",
                "mocap_quat",
            )
        }
        original_reset(env_ids)
        for name, expected in before.items():
            torch.testing.assert_close(getattr(state.data, name)[healthy], expected)
        audited["called"] = True

    state.invalid_physics = invalid_qacc_limit
    state.reset = audited_reset
    try:
        _, _, terminated, truncated, extras = env.step(
            torch.zeros((env.num_envs, 6), device=env.device)
        )
    finally:
        state.invalid_physics = original_invalid_physics
        state.reset = original_reset

    assert audited["called"]
    assert terminated.tolist() == [True] + [False] * (env.num_envs - 1)
    assert truncated.tolist() == [False] * env.num_envs
    assert extras["terminal_env_ids"].tolist() == [0]
    assert extras["terminal_invalid_physics"].tolist() == [True]
    diagnostics = extras["forcebench_diagnostic_metrics"]
    assert diagnostics["actual_invalid_envs"].item() == 1
    assert diagnostics["peer_truncations"].item() == 0
    assert env.episode_length_buf.tolist() == [0] + [1] * (env.num_envs - 1)


def test_mjlab_stays_synchronized_across_repeated_horizons(gpu_env) -> None:
    import torch

    gpu_env.reset()
    actions = torch.zeros((gpu_env.num_envs, 6), device=gpu_env.device)
    for _ in range(3):
        gpu_env.episode_length_buf[:] = gpu_env.max_episode_length - 1
        _, _, terminated, truncated, _ = gpu_env.step(actions)
        assert not bool(torch.any(terminated))
        assert bool(torch.all(truncated))
        assert gpu_env.episode_length_buf.tolist() == [0] * gpu_env.num_envs


def test_mjlab_matches_cpu_kinematics_dynamics_and_controllers(gpu_env) -> None:
    import mujoco
    import torch
    from scipy.spatial.transform import Rotation as R

    from envs.controllers.opspace import opspace
    from envs.tasks.insertion.contract import INSERTION_CONTRACT_V2 as cpu_spec

    state = gpu_env.forcebench_state
    model = mujoco.MjModel.from_xml_path("assets/mujoco/arena_finest_single.xml")
    data = mujoco.MjData(model)
    qpos_ids = np.asarray(
        [model.joint(f"joint{index}").qposadr[0] for index in range(1, 8)]
    )
    dof_ids = np.asarray(
        [model.joint(f"joint{index}").dofadr[0] for index in range(1, 8)]
    )
    site_id = model.site("pinch").id
    joint_pos = np.asarray((-0.2, 0.3, 0.4, -1.8, -0.3, 2.1, 1.2))
    joint_vel = np.asarray((0.1, -0.2, 0.05, 0.03, -0.04, 0.07, -0.02))
    data.qpos[:] = model.qpos0
    data.qpos[qpos_ids] = joint_pos
    data.qvel[:] = 0.0
    data.qvel[dof_ids] = joint_vel
    mujoco.mj_forward(model, data)

    state.data.qpos[0, :] = torch.as_tensor(
        data.qpos, device=state.device, dtype=torch.float32
    )
    state.data.qvel[0, :] = torch.as_tensor(
        data.qvel, device=state.device, dtype=torch.float32
    )
    gpu_env.sim.forward()
    np.testing.assert_allclose(
        state.data.site_xpos[0, state.pinch_site_id].cpu(),
        data.site_xpos[site_id],
        atol=3.0e-6,
    )

    jac_pos = np.zeros((3, model.nv))
    jac_rot = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jac_pos, jac_rot, site_id)
    cpu_jacobian = np.concatenate((jac_pos[:, dof_ids], jac_rot[:, dof_ids]), axis=0)
    np.testing.assert_allclose(
        state.site_jacobian(torch.tensor([0], device=state.device)).squeeze().cpu(),
        cpu_jacobian,
        atol=3.0e-5,
    )
    full_mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, full_mass)
    cpu_mass = full_mass[np.ix_(dof_ids, dof_ids)]
    np.testing.assert_allclose(state.arm_mass_matrix()[0].cpu(), cpu_mass, atol=2.0e-4)

    target_pos = data.site_xpos[site_id] + np.asarray((0.005, -0.003, 0.004))
    target_quat = (R.from_euler("z", 0.2) * R.from_euler("x", np.pi)).as_quat(
        scalar_first=True
    )
    state.target_pos[:] = torch.as_tensor(target_pos, device=state.device)
    state.target_quat[:] = torch.as_tensor(target_quat, device=state.device)
    pos_gains, ori_gains = cpu_spec.controller_presets["current"]
    cpu_torque = opspace(
        model,
        data,
        site_id,
        dof_ids,
        pos=target_pos,
        ori=target_quat,
        joint=cpu_spec.panda_home,
        gravity_comp=True,
        pos_gains=pos_gains,
        ori_gains=ori_gains,
        damping_ratio=cpu_spec.opspace_damping_ratio,
    )
    state.controller_mode = "mujoco_opspace"
    np.testing.assert_allclose(state.arm_torque()[0].cpu(), cpu_torque, atol=2.0e-3)

    pose_error = np.concatenate(
        (
            target_pos - data.site_xpos[site_id],
            (
                R.from_quat(target_quat, scalar_first=True)
                * R.from_matrix(data.site_xmat[site_id].reshape(3, 3)).inv()
            ).as_rotvec(),
        )
    )
    prop_gains = np.concatenate((pos_gains, ori_gains))
    task_wrench = prop_gains * pose_error - 2.0 * np.sqrt(prop_gains) * (
        cpu_jacobian @ joint_vel
    )
    cpu_jt_torque = cpu_jacobian.T @ task_wrench
    joint_dist = (
        np.asarray(cpu_spec.isaaclab_default_dof_position) - joint_pos + np.pi
    ) % (2.0 * np.pi) - np.pi
    null_accel = (
        cpu_spec.isaaclab_nullspace_stiffness * joint_dist
        - cpu_spec.isaaclab_nullspace_damping * joint_vel
    )
    mass_inv = np.linalg.pinv(cpu_mass, rcond=1.0e-6)
    task_mass = np.linalg.pinv(cpu_jacobian @ mass_inv @ cpu_jacobian.T, rcond=1.0e-4)
    jacobian_bar = mass_inv @ cpu_jacobian.T @ task_mass
    null_filter = np.eye(7) - cpu_jacobian.T @ jacobian_bar.T
    cpu_jt_torque += null_filter @ (cpu_mass @ null_accel)
    cpu_jt_torque += data.qfrc_bias[dof_ids]
    cpu_jt_torque = np.clip(
        cpu_jt_torque,
        -cpu_spec.isaaclab_torque_limit,
        cpu_spec.isaaclab_torque_limit,
    )
    state.controller_mode = "isaaclab_jt"
    np.testing.assert_allclose(state.arm_torque()[0].cpu(), cpu_jt_torque, atol=2.0e-3)
