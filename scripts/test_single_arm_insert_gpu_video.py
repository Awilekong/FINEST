from __future__ import annotations

import sys
import inspect
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

from dexjoco.training.gpu_video import (  # noqa: E402
    GPU_ACTOR_FORMAT,
    GPU_VIDEO_TASK_VERSION,
    episode_reset_keys,
    initial_recurrent_state,
    rollout_policy_on_gpu,
    select_render_trajectories,
    validate_gpu_video_task,
)
from dexjoco.sim.mjx.single_arm_insert import (  # noqa: E402
    GPU_XML_PATH,
    SingleArmInsertMjxEnv,
    default_config,
)
from dexjoco.sim.single_arm_insert_contract import ACTOR_FIELD_DIMS  # noqa: E402
from dexjoco.training.policy_export import export_recurrent_actor  # noqa: E402
from dexjoco.training.single_arm_insert_config import (  # noqa: E402
    compose_single_arm_config,
    resolved_config,
)
from dexjoco.training.single_arm_insert_visualization import (  # noqa: E402
    EVAL_METRIC_FIELDS,
)


def _task(**overrides):
    task = {
        "backend": "mjx_warp",
        "task_version": 2,
        "actor_format": "dexjoco_rsl_rl_recurrent_actor_v3",
    }
    task.update(overrides)
    return task


def test_gpu_video_task_constants_and_valid_contract():
    assert GPU_VIDEO_TASK_VERSION == 2
    assert GPU_ACTOR_FORMAT == "dexjoco_rsl_rl_recurrent_actor_v3"
    assert validate_gpu_video_task(_task()) == _task()


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"backend": "mujoco"}, "backend.*mjx_warp"),
        ({"task_version": 1}, "task_version.*2"),
        ({"actor_format": "legacy"}, "actor_format.*v3"),
    ],
)
def test_gpu_video_task_rejects_incompatible_contract(override, message):
    with pytest.raises(ValueError, match=message):
        validate_gpu_video_task(_task(**override))


def test_initial_recurrent_state_is_zero_and_episode_major():
    hidden, cell = initial_recurrent_state(
        layers=2,
        episodes=3,
        hidden_size=5,
        device=torch.device("cpu"),
    )

    assert hidden.shape == (2, 3, 5)
    assert cell.shape == (2, 3, 5)
    assert torch.count_nonzero(hidden) == 0
    assert torch.count_nonzero(cell) == 0


def test_select_render_trajectories_keeps_only_prefix():
    values = ["episode-0", "episode-1", "episode-2"]

    assert select_render_trajectories(values, 2) == values[:2]


@pytest.mark.parametrize("render_episodes", [0, -1, 4])
def test_select_render_trajectories_rejects_invalid_count(render_episodes):
    with pytest.raises(ValueError, match="0 < render_episodes <= episodes"):
        select_render_trajectories([1, 2, 3], render_episodes)


def test_episode_reset_keys_use_explicit_seed_plus_lane_index():
    import jax
    import jax.numpy as jp

    expected = jp.stack([jax.random.PRNGKey(70), jax.random.PRNGKey(71)])

    np.testing.assert_array_equal(episode_reset_keys(70, 2), expected)


class _NonUnitNormalizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.linspace(-0.4, 0.4, 25))
        self.register_buffer("variance", torch.linspace(0.5, 2.0, 25))

    def forward(self, observation):
        return (observation - self.mean) / torch.sqrt(self.variance)


class _GpuVideoPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor_obs_normalizer = _NonUnitNormalizer()
        self.memory_a = nn.Module()
        self.memory_a.rnn = nn.LSTM(25, 8, 1)
        self.actor_layer_norm = nn.Identity()
        self.actor = nn.Linear(8, 6)
        self.actor_obs_normalization = True


@pytest.fixture(scope="module")
def gpu_rollout_inputs(tmp_path_factory):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the real MJX-Warp rollout test")
    cfg = compose_single_arm_config(
        "train",
        overrides=[
            "simulation.backend=mjx_warp",
            "simulation.gpu.num_envs_per_device=2",
        ],
    )
    data = resolved_config(cfg)
    nominal_model = mujoco.MjModel.from_xml_path(str(GPU_XML_PATH))
    peg_body = nominal_model.body("industreal_round_peg_8mm").id
    data["environment"]["held_peg_mass"] = float(
        nominal_model.body_mass[peg_body] * 60.0
    )
    config = default_config(data["environment"], data["simulation"])
    config.episode_length = 2
    env = SingleArmInsertMjxEnv(
        policy_config=data["policy"],
        config=config,
    )

    torch.manual_seed(7)
    policy = _GpuVideoPolicy()
    with torch.no_grad():
        policy.actor.weight[:2].zero_()
        policy.actor.bias.copy_(
            torch.tensor([2.5, -2.5, 0.2, 0.2, 0.2, 0.2])
        )
    actor_path = tmp_path_factory.mktemp("gpu-video") / "actor.ts"
    export_recurrent_actor(
        policy,
        actor_path,
        checkpoint_path=actor_path.parent / "model_1.pt",
    )
    actor = torch.jit.load(str(actor_path), map_location="cuda:0").eval()
    metadata = {
        "backend": "mjx_warp",
        "task_version": GPU_VIDEO_TASK_VERSION,
        "actor_format": GPU_ACTOR_FORMAT,
        "observation_size": 25,
        "action_size": 6,
        "recurrent_hidden_size": 8,
        "recurrent_num_layers": 1,
    }
    return env, actor, metadata


def _rollout(inputs, policy_name):
    env, actor, metadata = inputs
    return rollout_policy_on_gpu(
        raw_env=env,
        actor=actor,
        metadata=metadata,
        episodes=2,
        render_episodes=1,
        max_steps=4,
        seed=1234,
        policy_name=policy_name,
    )


def _numeric_rows(rows):
    return np.asarray(
        [
            [row["reward"], row["action_norm"], row["action_delta_norm"]]
            for row in rows
        ]
    )


def _assert_warp_repeat_is_stable(first, second, *, bitwise_seeded_action):
    first_values = _numeric_rows(first.rows)
    second_values = _numeric_rows(second.rows)
    first_steps = [
        index for index, row in enumerate(first.rows) if row["step"] == 0
    ]
    # Warp contact atomics are not bitwise deterministic.  Seeded action
    # generation is exact at the common initial state; subsequent trained
    # actions and rewards are bounded after small solver-ordering drift.
    if bitwise_seeded_action:
        np.testing.assert_array_equal(
            first_values[first_steps, 1:], second_values[first_steps, 1:]
        )
    else:
        np.testing.assert_allclose(
            first_values[first_steps, 1:],
            second_values[first_steps, 1:],
            rtol=0.0,
            atol=1.0e-8,
        )
    np.testing.assert_allclose(
        first_values[:, 0],
        second_values[:, 0],
        rtol=0.03,
        atol=0.02,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        first_values[:, 1:],
        second_values[:, 1:],
        rtol=0.01,
        atol=0.001,
        equal_nan=True,
    )


def _actor_field_slice(actor_fields, field):
    offset = 0
    for name in actor_fields:
        width = ACTOR_FIELD_DIMS[name]
        if name == field:
            return slice(offset, offset + width)
        offset += width
    raise AssertionError(f"missing actor field: {field}")


def test_real_gpu_rollout_is_batched_deterministic_and_host_captured(
    gpu_rollout_inputs,
):
    trained = _rollout(gpu_rollout_inputs, "trained")
    trained_repeat = _rollout(gpu_rollout_inputs, "trained")
    random = _rollout(gpu_rollout_inputs, "random")
    random_repeat = _rollout(gpu_rollout_inputs, "random")

    assert trained.timings["backend"] == "mjx_warp"
    assert trained.timings["gpu_rollout_seconds"] >= 0.0
    assert trained.timings["device_transfer_seconds"] >= 0.0
    assert trained.timings["max_policy_action_abs"] == 1.0
    assert trained.aggregate["episodes"] == 2
    assert trained.aggregate["mean_episode_length"] == 2.0
    assert len(trained.rows) == 4
    assert all(
        [row["step"] for row in trained.rows if row["episode"] == episode]
        == [0, 1]
        for episode in range(2)
    )
    assert len(trained.episodes) == 1
    assert all(tuple(row) == EVAL_METRIC_FIELDS for row in trained.rows)
    _assert_warp_repeat_is_stable(
        trained, trained_repeat, bitwise_seeded_action=False
    )
    _assert_warp_repeat_is_stable(
        random, random_repeat, bitwise_seeded_action=True
    )
    assert not np.allclose(
        _numeric_rows(trained.rows)[:, 1],
        _numeric_rows(random.rows)[:, 1],
    )

    captured = trained.episodes[0]
    assert captured.states.data.qpos.shape[0] == len(
        captured.normalized_wrenches
    )
    assert len(captured.true_socket_positions) == len(
        captured.normalized_wrenches
    )
    assert len(captured.observed_socket_positions) == len(
        captured.normalized_wrenches
    )
    assert isinstance(captured.states.data.qpos, np.ndarray)
    assert isinstance(captured.normalized_wrenches, np.ndarray)
    assert captured.normalized_wrenches.shape[1] == 6
    assert captured.true_socket_positions.shape[1] == 3
    assert captured.observed_socket_positions.shape[1] == 3
    assert not np.array_equal(
        captured.true_socket_positions,
        captured.observed_socket_positions,
    )

    env, actor, _ = gpu_rollout_inputs
    np.testing.assert_allclose(
        [row["held_peg_mass_scale"] for row in trained.rows],
        60.0,
        rtol=1.0e-6,
    )
    np.testing.assert_allclose(
        [row["held_peg_mass"] for row in trained.rows],
        env._env_config["held_peg_mass"],
        rtol=1.0e-6,
    )

    actor_observations = np.array(captured.states.obs["state"], copy=True)
    with torch.inference_mode():
        expected_normalized = actor.normalizer(
            torch.as_tensor(actor_observations, device="cuda:0")
        ).cpu().numpy()
    wrench_slice = _actor_field_slice(
        env._task_contract.actor_fields, "wrist_wrench"
    )
    np.testing.assert_allclose(
        captured.normalized_wrenches,
        expected_normalized[:, wrench_slice],
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_array_equal(
        captured.true_socket_positions,
        captured.states.info["fixed_tip"],
    )
    np.testing.assert_array_equal(
        captured.observed_socket_positions,
        captured.states.info["fixed_tip"]
        + captured.states.info["socket_noise_bias"]
        + captured.states.info["socket_noise_step"],
    )

    hidden, cell = initial_recurrent_state(1, 1, 8, "cuda:0")
    previous_filtered = torch.zeros(6, device="cuda:0")
    episode_rows = [row for row in trained.rows if row["episode"] == 0]
    with torch.inference_mode():
        first_observation = torch.as_tensor(
            actor_observations[:1], device="cuda:0"
        )
        first_raw, first_hidden, first_cell, _ = actor.forward_with_normalized(
            first_observation, hidden, cell
        )
        memory_raw, _, _, _ = actor.forward_with_normalized(
            first_observation, first_hidden, first_cell
        )
        assert not torch.equal(first_raw[:, 2:], memory_raw[:, 2:])

        for step, observation in enumerate(actor_observations):
            raw_action, hidden, cell, _ = actor.forward_with_normalized(
                torch.as_tensor(observation[None], device="cuda:0"),
                hidden,
                cell,
            )
            assert torch.max(torch.abs(raw_action)) > 1.0
            clipped = torch.clip(raw_action[0], -1.0, 1.0)
            filtered = 0.07 * clipped + 0.93 * previous_filtered
            assert episode_rows[step]["action_norm"] == pytest.approx(
                torch.linalg.norm(filtered).item(), abs=1.0e-6
            )
            assert episode_rows[step]["action_delta_norm"] == pytest.approx(
                torch.linalg.norm(filtered - previous_filtered).item(),
                abs=1.0e-6,
            )
            previous_filtered = filtered

    import dexjoco.training.gpu_video as gpu_video

    source = inspect.getsource(gpu_video)
    assert "scripts.train_single_arm_insert_sb3" not in source
    assert "_make_single_env" not in source
    assert source.count("jax.device_get(") == 1
