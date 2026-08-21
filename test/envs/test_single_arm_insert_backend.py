from __future__ import annotations

# ruff: noqa: E402

import copy
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("mjlab")


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.mjlab.config import (
    MAX_ITERATIONS,
    NUM_STEPS_PER_ENV,
    PPO_RECIPES,
    canonical_environment,
    derive_training_plan,
    resolved_config,
    task_calibrated_agent_contract,
    task_config,
)
from envs.rl.common.profile import compose_profile
from envs.rl.mjlab.benchmark import select_capacity_candidate
from envs.rl.mjlab.task import make_runner_cfg
from envs.rl.mjlab.state import SingleArmInsertState
from envs.rl.sb3.config import compose_single_arm_config
from envs.tasks import BackendId, resolve_task


def _gpu_config(overrides: list[str] | None = None) -> dict:
    _, source = compose_profile(
        ROOT / "config/regular_insert/mjlab/default/train.yaml",
        overrides=overrides or (),
    )
    return resolved_config(source, mode="train")


def _connector_gpu_config(overrides: list[str] | None = None) -> dict:
    _, source = compose_profile(
        ROOT
        / "config/connector_insert/mjlab/"
        "usb_a_phase_episode_noise_5deg_5m/train.yaml",
        overrides=overrides or (),
    )
    return resolved_config(source, mode="train")


def _reward_gpu_config(recipe: str) -> dict:
    return _gpu_config(
        [f"_shared/reward_recipes/mjlab@_global_={recipe}"]
    )


def test_cpu_and_gpu_training_configs_are_independent() -> None:
    cpu = compose_single_arm_config("train")
    gpu = _gpu_config()

    assert "mjlab" not in cpu.environment
    assert "runtime" not in cpu
    assert "physics_profile" not in gpu["environment"]
    assert "mjlab" not in gpu["environment"]
    assert "algorithm" not in gpu
    assert gpu["training"] == {
        "total_timesteps": 20_000_000,
        "recipe": "factory_v1",
    }
    assert gpu["reward_recipe"] == "factory_v1"


def test_task_calibrated_gpu_ppo_recipe_presets_are_fixed_in_code() -> None:
    config = _gpu_config()
    contract = task_calibrated_agent_contract()
    runner = make_runner_cfg(config)

    assert runner.num_steps_per_env == NUM_STEPS_PER_ENV == 128
    assert runner.max_iterations == MAX_ITERATIONS == 611
    assert runner.actor.rnn_hidden_dim == 1_024
    assert runner.actor.rnn_num_layers == 2
    assert runner.actor.layer_norm_enabled is True
    assert runner.actor.obs_normalization is False
    assert runner.critic.obs_normalization is False
    assert runner.actor.output_init_gain == pytest.approx(0.01)
    assert runner.actor.distribution_cfg["std_type"] == "log"
    assert runner.algorithm.num_mini_batches == 64
    assert runner.algorithm.num_learning_epochs == 4
    assert runner.algorithm.learning_rate == pytest.approx(1.0e-4)
    assert runner.algorithm.desired_kl == pytest.approx(0.008)
    assert runner.algorithm.entropy_coef == pytest.approx(0.0)
    assert runner.algorithm.value_loss_coef == pytest.approx(2.0)
    assert runner.algorithm.gamma == pytest.approx(0.995)
    assert runner.algorithm.normalize_advantage_per_mini_batch is False
    assert runner.algorithm.class_name.endswith(":ForceBenchPPO")
    assert contract["algorithm"]["optimizer"] == "adam"
    assert contract["recipe_version"] == "factory_v1"
    assert isinstance(runner.logger, dict)
    assert runner.logger["class_name"].endswith(":ForceBenchWandbLogWriter")
    assert runner.logger["global_steps_per_iteration"] == 256 * 128

    disabled = make_runner_cfg(_gpu_config(["logging.mode=disabled"]))
    assert disabled.logger["class_name"].endswith(":ForceBenchNullLogWriter")


def test_ppo_recipes_do_not_contain_reward_parameters() -> None:
    expected_fields = {
        "name",
        "learning_rate",
        "desired_kl",
        "entropy_coef",
        "value_loss_coef",
        "hidden_dims",
        "rnn_hidden_dim",
        "rnn_num_layers",
    }

    for recipe in PPO_RECIPES.values():
        assert set(vars(recipe)) == expected_fields


@pytest.mark.parametrize(
    ("recipe", "learning_rate", "desired_kl", "entropy_coef"),
    [
        ("factory_v1", 1.0e-4, 8.0e-3, 0.0),
        ("factory_explore_v1", 1.0e-4, 8.0e-3, 1.0e-3),
        ("factory_fast_v1", 2.0e-4, 1.2e-2, 1.0e-3),
        ("factory_fast_explore_v1", 2.0e-4, 1.2e-2, 3.0e-3),
        ("factory_contact_explore_v1", 1.0e-4, 8.0e-3, 1.0e-2),
        ("factory_contact_explore_light_v1", 1.0e-4, 8.0e-3, 1.0e-2),
        ("factory_contact_z_v1", 1.0e-4, 8.0e-3, 1.0e-2),
        ("factory_contact_z_light_v1", 1.0e-4, 8.0e-3, 1.0e-2),
        ("factory_force_insert_v1", 1.0e-4, 8.0e-3, 1.0e-2),
        ("factory_force_insert_fast_v1", 1.0e-4, 8.0e-3, 1.0e-2),
        ("factory_force_insert_stable_v1", 1.0e-4, 8.0e-3, 1.0e-3),
        ("factory_force_insert_stable_xy_v1", 1.0e-4, 8.0e-3, 1.0e-3),
        (
            "factory_force_insert_stable_xy_tight_v1",
            1.0e-4,
            8.0e-3,
            1.0e-3,
        ),
        ("factory_force_insert_xy_progress_v1", 1.0e-4, 8.0e-3, 1.0e-3),
        (
            "factory_force_insert_calibrated_gate_v1",
            1.0e-4,
            8.0e-3,
            1.0e-3,
        ),
        ("factory_force_insert_dense_z_v1", 1.0e-4, 8.0e-3, 1.0e-3),
        (
            "factory_force_insert_phase_search_v1",
            2.0e-4,
            1.2e-2,
            3.0e-3,
        ),
        (
            "factory_force_insert_phase_search_explore_v1",
            1.0e-4,
            8.0e-3,
            1.0e-2,
        ),
        (
            "factory_force_insert_multiscale_v1",
            2.0e-4,
            1.2e-2,
            3.0e-3,
        ),
        (
            "factory_force_insert_multiscale_precision_v1",
            2.0e-4,
            1.2e-2,
            3.0e-3,
        ),
        (
            "factory_force_insert_contact_gate_v1",
            2.0e-4,
            1.2e-2,
            3.0e-3,
        ),
        (
            "factory_force_insert_contact_gate_early_v1",
            2.0e-4,
            1.2e-2,
            3.0e-3,
        ),
        (
            "factory_force_insert_staged_dense_z50_v1",
            2.0e-4,
            1.2e-2,
            3.0e-3,
        ),
        (
            "factory_force_insert_staged_dense_z20_v1",
            2.0e-4,
            1.2e-2,
            3.0e-3,
        ),
        (
            "factory_force_insert_staged_linear_z10_v1",
            2.0e-4,
            1.2e-2,
            3.0e-3,
        ),
        (
            "factory_force_insert_staged_linear_z25_v1",
            2.0e-4,
            1.2e-2,
            3.0e-3,
        ),
    ],
)
def test_gpu_recipe_selection_reaches_runner_contract(
    recipe: str,
    learning_rate: float,
    desired_kl: float,
    entropy_coef: float,
) -> None:
    runner = make_runner_cfg(_gpu_config([f"training.recipe={recipe}"]))
    assert runner.algorithm.learning_rate == pytest.approx(learning_rate)
    assert runner.algorithm.desired_kl == pytest.approx(desired_kl)
    assert runner.algorithm.entropy_coef == pytest.approx(entropy_coef)


@pytest.mark.parametrize(
    (
        "recipe",
        "action_penalty",
        "gradient_penalty",
        "xy_dist_coef",
        "xy_progress_scale",
        "z_dist_coef",
        "z_progress_scale",
    ),
    [
        ("factory_v1", 0.3, 0.6, [50.0, 2.0], 0.0, [20.0, 4.0], 0.0),
        (
            "factory_contact_explore_v1",
            0.15,
            0.3,
            [50.0, 2.0],
            0.0,
            [20.0, 4.0],
            0.0,
        ),
        (
            "factory_contact_explore_light_v1",
            0.05,
            0.1,
            [50.0, 2.0],
            0.0,
            [20.0, 4.0],
            0.0,
        ),
        (
            "factory_contact_z_v1",
            0.15,
            0.3,
            [50.0, 2.0],
            0.0,
            [200.0, 4.0],
            0.0,
        ),
        (
            "factory_contact_z_light_v1",
            0.05,
            0.1,
            [50.0, 2.0],
            0.0,
            [200.0, 4.0],
            0.0,
        ),
        (
            "factory_force_insert_v1",
            0.01,
            0.02,
            [50.0, 2.0],
            0.0,
            [200.0, 4.0],
            500.0,
        ),
        (
            "factory_force_insert_fast_v1",
            0.01,
            0.02,
            [50.0, 2.0],
            0.0,
            [200.0, 4.0],
            500.0,
        ),
        (
            "factory_force_insert_stable_v1",
            0.05,
            0.1,
            [50.0, 2.0],
            0.0,
            [200.0, 4.0],
            1000.0,
        ),
        (
            "factory_force_insert_stable_xy_v1",
            0.05,
            0.1,
            [500.0, 2.0],
            0.0,
            [200.0, 4.0],
            1000.0,
        ),
        (
            "factory_force_insert_stable_xy_tight_v1",
            0.05,
            0.1,
            [1000.0, 2.0],
            0.0,
            [200.0, 4.0],
            1000.0,
        ),
        (
            "factory_force_insert_xy_progress_v1",
            0.05,
            0.1,
            [200.0, 2.0],
            1000.0,
            [200.0, 4.0],
            1000.0,
        ),
        (
            "factory_force_insert_calibrated_gate_v1",
            0.05,
            0.1,
            [500.0, 2.0],
            0.0,
            [200.0, 4.0],
            1000.0,
        ),
        (
            "factory_force_insert_dense_z_v1",
            0.05,
            0.1,
            [500.0, 2.0],
            0.0,
            [50.0, 4.0],
            5000.0,
        ),
        (
            "factory_force_insert_phase_search_v1",
            0.01,
            0.02,
            [500.0, 2.0],
            0.0,
            [200.0, 4.0],
            2000.0,
        ),
        (
            "factory_force_insert_phase_search_explore_v1",
            0.01,
            0.02,
            [500.0, 2.0],
            0.0,
            [200.0, 4.0],
            2000.0,
        ),
    ],
)
def test_gpu_reward_recipe_selection_reaches_task_reward_contract(
    recipe: str,
    action_penalty: float,
    gradient_penalty: float,
    xy_dist_coef: list[float],
    xy_progress_scale: float,
    z_dist_coef: list[float],
    z_progress_scale: float,
) -> None:
    contract = task_config(_reward_gpu_config(recipe))
    reward = contract["environment"]["reward"]["tacinsert"]
    assert reward["action_penalty_scale"] == pytest.approx(action_penalty)
    assert reward["action_gradient_penalty_scale"] == pytest.approx(gradient_penalty)
    assert reward["xy_dist_coef"] == pytest.approx(xy_dist_coef)
    assert reward["xy_progress_scale"] == pytest.approx(xy_progress_scale)
    assert reward["z_dist_coef"] == pytest.approx(z_dist_coef)
    assert reward["z_progress_scale"] == pytest.approx(z_progress_scale)
    assert reward["phase_gating"]["z_gate_periodic_sharpness"] == pytest.approx(1.0)


def test_mjlab_runtime_preserves_explicit_yaml_reward_values() -> None:
    config = _gpu_config(
        [
            "environment.reward.tacinsert.xy_dist_scale=7.5",
            "environment.reward.tacinsert.z_gate_sharpness=321.0",
            "environment.reward.tacinsert.action_penalty_scale=0.125",
        ]
    )

    reward = task_config(config)["environment"]["reward"]["tacinsert"]

    assert reward["xy_dist_scale"] == pytest.approx(7.5)
    assert reward["z_gate_sharpness"] == pytest.approx(321.0)
    assert reward["action_penalty_scale"] == pytest.approx(0.125)


def test_ppo_recipe_selection_does_not_change_reward() -> None:
    baseline = task_config(_gpu_config())["environment"]["reward"]
    selected = task_config(
        _gpu_config(["training.recipe=factory_force_insert_fast_v1"])
    )["environment"]["reward"]

    assert selected == baseline


@pytest.mark.parametrize(
    ("recipe", "z_dist_scale"),
    [
        ("factory_force_insert_phase_search_v1", 10.0),
        ("factory_force_insert_phase_search_explore_v1", 25.0),
    ],
)
def test_gpu_phase_search_recipe_strengthens_only_strictly_gated_milestones(
    recipe: str,
    z_dist_scale: float,
) -> None:
    reward = task_config(
        _reward_gpu_config(recipe)
    )["environment"]["reward"]["tacinsert"]
    assert reward["z_dist_scale"] == pytest.approx(z_dist_scale)
    assert reward["engage_half_scale"] == pytest.approx(5.0)
    assert reward["engage_scale"] == pytest.approx(10.0)
    assert reward["success_scale"] == pytest.approx(25.0)
    assert reward["phase_gating"]["z_gate_enabled"]
    assert reward["phase_gating"]["milestone_gate_enabled"]


@pytest.mark.parametrize(
    ("recipe", "fine_scale", "fine_weight"),
    [
        ("factory_force_insert_multiscale_v1", 4.0, 0.8),
        ("factory_force_insert_multiscale_precision_v1", 8.0, 1.0),
    ],
)
def test_gpu_multiscale_recipe_adds_submillimeter_xy_signal(
    recipe: str,
    fine_scale: float,
    fine_weight: float,
) -> None:
    reward = task_config(
        _reward_gpu_config(recipe)
    )["environment"]["reward"]["tacinsert"]
    assert reward["xy_dist_coef"] == pytest.approx([50.0, 2.0])
    assert reward["xy_fine_dist_coef"] == pytest.approx([4_000.0, 2.0])
    assert reward["xy_fine_dist_scale"] == pytest.approx(fine_scale)
    assert reward["phase_gating"]["z_gate_fine_weight"] == pytest.approx(fine_weight)
    assert reward["phase_gating"]["z_gate_enabled"]
    assert reward["phase_gating"]["milestone_gate_enabled"]


@pytest.mark.parametrize(
    ("recipe", "activation_depths", "activation_width"),
    [
        ("factory_force_insert_contact_gate_v1", 1.25, 0.15),
        ("factory_force_insert_contact_gate_early_v1", 1.75, 0.25),
    ],
)
def test_gpu_contact_gate_defers_strict_phase_weight_until_contact(
    recipe: str,
    activation_depths: float,
    activation_width: float,
) -> None:
    reward = task_config(
        _reward_gpu_config(recipe)
    )["environment"]["reward"]["tacinsert"]
    phase = reward["phase_gating"]
    assert reward["z_progress_scale"] == pytest.approx(5_000.0)
    assert phase["z_gate_fine_weight"] == pytest.approx(1.0)
    assert phase["z_gate_fine_activation_depths"] == pytest.approx(
        activation_depths
    )
    assert phase["z_gate_fine_activation_width_depths"] == pytest.approx(
        activation_width
    )
    assert phase["z_gate_enabled"]
    assert phase["milestone_gate_enabled"]


@pytest.mark.parametrize(
    ("recipe", "z_coef"),
    [
        ("factory_force_insert_staged_dense_z50_v1", 50.0),
        ("factory_force_insert_staged_dense_z20_v1", 20.0),
    ],
)
def test_gpu_staged_dense_recipe_activates_precision_near_contact(
    recipe: str,
    z_coef: float,
) -> None:
    reward = task_config(
        _reward_gpu_config(recipe)
    )["environment"]["reward"]["tacinsert"]
    phase = reward["phase_gating"]
    assert reward["xy_fine_dist_coef"] == pytest.approx([4_000.0, 2.0])
    assert reward["xy_fine_activation_depths"] == pytest.approx(2.0)
    assert reward["xy_fine_activation_width_depths"] == pytest.approx(0.25)
    assert reward["z_dist_coef"] == pytest.approx([z_coef, 4.0])
    assert reward["z_dist_scale"] == pytest.approx(10.0)
    assert phase["z_gate_fine_activation_depths"] == pytest.approx(1.25)
    assert phase["z_gate_fine_activation_width_depths"] == pytest.approx(0.15)
    assert phase["z_gate_enabled"]
    assert phase["milestone_gate_enabled"]


@pytest.mark.parametrize(
    ("recipe", "linear_scale"),
    [
        ("factory_force_insert_staged_linear_z10_v1", 10.0),
        ("factory_force_insert_staged_linear_z25_v1", 25.0),
    ],
)
def test_gpu_staged_linear_recipe_keeps_far_field_z_gradient(
    recipe: str,
    linear_scale: float,
) -> None:
    reward = task_config(
        _reward_gpu_config(recipe)
    )["environment"]["reward"]["tacinsert"]
    assert reward["z_linear_dist_scale"] == pytest.approx(linear_scale)
    assert reward["z_linear_dist_max_depths"] == pytest.approx(8.0)
    assert reward["phase_gating"]["z_gate_fine_activation_depths"] == pytest.approx(
        1.25
    )


@pytest.mark.parametrize(
    ("recipe", "gate_sharpness"),
    [
        ("factory_force_insert_contact_precision_gate500_v1", 500.0),
        ("factory_force_insert_contact_precision_gate1k_v1", 1_000.0),
        ("factory_force_insert_contact_precision_gate2k_v1", 2_000.0),
    ],
)
def test_gpu_contact_precision_recipe_requires_submillimeter_alignment(
    recipe: str,
    gate_sharpness: float,
) -> None:
    reward = task_config(
        _reward_gpu_config(recipe)
    )["environment"]["reward"]["tacinsert"]
    assert reward["xy_fine_dist_coef"] == pytest.approx([8_000.0, 2.0])
    assert reward["xy_fine_dist_scale"] == pytest.approx(12.0)
    assert reward["z_gate_sharpness"] == pytest.approx(gate_sharpness)
    assert reward["phase_gating"]["z_gate_fine_weight"] == pytest.approx(1.0)
    assert reward["phase_gating"]["z_gate_enabled"]
    assert reward["phase_gating"]["milestone_gate_enabled"]


@pytest.mark.parametrize(
    ("recipe", "gate_sharpness"),
    [
        ("factory_force_insert_tactile_contact_gate250_v1", 250.0),
        ("factory_force_insert_tactile_contact_gate500_v1", 500.0),
    ],
)
def test_gpu_tactile_contact_recipe_reaches_contact_before_exact_phase(
    recipe: str,
    gate_sharpness: float,
) -> None:
    reward = task_config(
        _reward_gpu_config(recipe)
    )["environment"]["reward"]["tacinsert"]
    phase = reward["phase_gating"]
    assert reward["z_gate_sharpness"] == pytest.approx(gate_sharpness)
    assert phase["z_gate_fine_weight"] == pytest.approx(0.0)
    assert phase["z_gate_enabled"]
    assert phase["milestone_gate_enabled"]


@pytest.mark.parametrize(
    "recipe",
    [
        "factory_force_insert_tactile_progress_v1",
        "factory_force_insert_tactile_progress_explore_v1",
    ],
)
def test_gpu_tactile_progress_recipe_rewards_only_real_insertion_depth(
    recipe: str,
) -> None:
    reward = task_config(
        _reward_gpu_config(recipe)
    )["environment"]["reward"]["tacinsert"]
    assert reward["z_dist_scale"] == pytest.approx(0.0)
    assert reward["staged_z_progress_enabled"]
    assert reward["xy_dist_coef"] == pytest.approx([200.0, 2.0])
    assert reward["xy_dist_scale"] == pytest.approx(0.0)
    assert reward["xy_progress_scale"] == pytest.approx(5_000.0)
    assert "xy_fine_dist_coef" not in reward
    assert reward["entry_progress_scale"] == pytest.approx(5_000.0)
    assert reward["insertion_depth_scale"] == pytest.approx(1_000.0)
    assert reward["insertion_progress_scale"] == pytest.approx(5_000.0)
    assert reward["phase_gating"]["z_gate_fine_weight"] == pytest.approx(0.0)
    assert reward["phase_gating"]["milestone_gate_enabled"]


def test_staged_z_progress_caps_approach_reward_at_entry_plane() -> None:
    previous = torch.tensor([0.030, 0.014, 0.010, 0.006])
    current = torch.tensor([0.020, 0.012, 0.008, 0.010])
    entry_progress, insertion_depth, insertion_progress = (
        SingleArmInsertState._staged_z_progress(
            current,
            previous,
            entry_remaining_z=0.010,
        )
    )
    assert entry_progress.tolist() == pytest.approx([0.010, 0.002, 0.0, 0.0])
    assert insertion_depth.tolist() == pytest.approx([0.0, 0.0, 0.002, 0.0])
    assert insertion_progress.tolist() == pytest.approx(
        [0.0, 0.0, 0.002, -0.004]
    )


def test_staged_z_progress_can_be_normalized_by_insertion_depth() -> None:
    entry_progress, insertion_depth, insertion_progress = (
        SingleArmInsertState._staged_z_progress(
            torch.tensor([0.020, 0.008]),
            torch.tensor([0.030, 0.010]),
            entry_remaining_z=0.010,
            normalization_depth_m=0.010,
        )
    )
    assert entry_progress.tolist() == pytest.approx([1.0, 0.0])
    assert insertion_depth.tolist() == pytest.approx([0.0, 0.2])
    assert insertion_progress.tolist() == pytest.approx([0.0, 0.2])


def test_split_staged_z_reward_does_not_phase_gate_approach() -> None:
    reward = SingleArmInsertState._split_staged_z_reward(
        entry_progress=torch.tensor([0.1, 0.1, 0.0]),
        insertion_depth=torch.tensor([0.0, 0.0, 0.5]),
        insertion_progress=torch.tensor([0.0, 0.0, 0.1]),
        xy_dist=torch.tensor([0.0, 0.002, 0.0]),
        phase_gate=torch.tensor([0.0, 0.0, 0.5]),
        entry_progress_scale=1.0,
        insertion_depth_scale=1.0,
        insertion_progress_scale=1.0,
        entry_xy_gate_sharpness=100.0,
        insertion_xy_gate_sharpness=500.0,
    )
    assert reward.tolist() == pytest.approx(
        [0.1, 0.1 * torch.exp(torch.tensor(-0.2)).item(), 0.3]
    )


def test_split_staged_z_reward_accepts_continuous_alignment_gate() -> None:
    reward = SingleArmInsertState._split_staged_z_reward(
        entry_progress=torch.tensor([0.1, 0.0]),
        insertion_depth=torch.tensor([0.0, 0.5]),
        insertion_progress=torch.tensor([0.0, 0.1]),
        xy_dist=torch.tensor([0.002, 0.002]),
        phase_gate=torch.tensor([0.0, 0.0]),
        entry_progress_scale=1.0,
        insertion_depth_scale=1.0,
        insertion_progress_scale=1.0,
        entry_xy_gate_sharpness=100.0,
        insertion_xy_gate_sharpness=500.0,
        insertion_alignment_gate=torch.tensor([0.0, 0.25]),
    )
    assert reward.tolist() == pytest.approx(
        [0.1 * torch.exp(torch.tensor(-0.2)).item(), 0.15]
    )


def test_qacc_safety_penalizes_only_the_world_with_high_qacc() -> None:
    risk, invalid = SingleArmInsertState._qacc_safety_rewards(
        torch.tensor([1000.0, 3500.0, 5000.0, 5001.0]),
        soft_threshold=2000.0,
        invalid_threshold=5000.0,
        risk_scale=2.0,
        invalid_terminal_scale=10.0,
    )
    assert risk.tolist() == pytest.approx([0.0, -0.5, -2.0, -2.0])
    assert invalid.tolist() == pytest.approx([0.0, 0.0, 0.0, -10.0])


def test_staged_insertion_gate_requires_xy_and_yaw_alignment() -> None:
    gate = SingleArmInsertState._insertion_alignment_gate(
        torch.tensor([0.0, 0.003, 0.0]),
        torch.deg2rad(torch.tensor([0.0, 0.0, 10.0])),
        xy_threshold_m=0.00075,
        xy_width_m=0.00025,
        yaw_threshold_deg=2.0,
        yaw_width_deg=0.5,
    )
    assert gate[0] > 0.9
    assert gate[1] < 1.0e-3
    assert gate[2] < 1.0e-6


def test_fast_gpu_recipe_reduces_recurrent_compute() -> None:
    runner = make_runner_cfg(
        _gpu_config(["training.recipe=factory_force_insert_fast_v1"])
    )
    assert runner.actor.hidden_dims == (256, 128, 64)
    assert runner.actor.rnn_hidden_dim == 512
    assert runner.actor.rnn_num_layers == 1
    assert runner.critic.hidden_dims == runner.actor.hidden_dims
    assert runner.critic.rnn_hidden_dim == runner.actor.rnn_hidden_dim
    assert runner.critic.rnn_num_layers == runner.actor.rnn_num_layers


def test_unknown_gpu_recipe_is_rejected() -> None:
    with pytest.raises(ValueError, match="training.recipe"):
        _gpu_config(["training.recipe=unknown"])


def test_gpu_environment_accepts_disabled_xy_progress_from_older_runs() -> None:
    current = _gpu_config()["environment"]
    historical = copy.deepcopy(current)
    del historical["reward"]["tacinsert"]["xy_progress_scale"]

    assert canonical_environment(historical) == current


def test_gpu_ids_are_explicit_and_selectable() -> None:
    assert _gpu_config()["runtime"]["gpu_ids"] == [0]
    assert _gpu_config(["runtime.gpu_ids=[1,3]"])["runtime"]["gpu_ids"] == [1, 3]
    with pytest.raises(ValueError, match="explicit list"):
        _gpu_config(["runtime.gpu_ids=all"])


def test_gpu_regular_and_connector_assets_are_selected_by_task_profile() -> None:
    assert _gpu_config()["environment"]["asset_id"] is None

    assert _connector_gpu_config()["environment"]["asset_id"] == (
        "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2"
    )
    asset_id = "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2"
    config = _connector_gpu_config([f"environment.asset_id={asset_id}"])
    assert config["environment"]["asset_id"] == asset_id


@pytest.mark.parametrize(
    ("task_id", "asset_id"),
    [
        ("charger_insert", "charger_z_v1"),
        ("gear_insert", "native_z_involute_gear_recess_v1"),
    ],
)
def test_gpu_backend_resolves_specialized_assets(
    task_id: str,
    asset_id: str,
) -> None:
    resolved = resolve_task(task_id, asset_id, BackendId.MJLAB)
    assert resolved.asset_id == asset_id


@pytest.mark.parametrize(
    ("world_size", "num_envs_per_gpu"),
    [(1, 256), (2, 128), (4, 64)],
)
def test_training_plan_evenly_distributes_total_environments(
    world_size: int,
    num_envs_per_gpu: int,
) -> None:
    plan = derive_training_plan(_gpu_config(), world_size=world_size)
    assert plan.num_mini_batches == 64
    assert plan.num_envs == 256
    assert plan.num_envs_per_gpu == num_envs_per_gpu
    assert plan.effective_minibatch_size == 512
    assert plan.global_batch_size == 256 * 128
    assert plan.optimizer_steps_per_iteration == 256
    assert plan.scheduled_timesteps >= plan.target_timesteps


def test_total_environments_must_split_evenly_across_gpus() -> None:
    with pytest.raises(ValueError, match="evenly divisible"):
        derive_training_plan(_gpu_config(), world_size=3)


@pytest.mark.parametrize("num_envs", [0, -1])
def test_env_count_must_be_positive(num_envs: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        _gpu_config([f"runtime.num_envs={num_envs}"])


def test_recurrent_minibatch_uses_closest_complete_sequence_layout() -> None:
    config = _gpu_config(["runtime.num_envs=258"])
    plan = derive_training_plan(config, world_size=3)
    assert plan.num_envs_per_gpu == 86
    assert plan.num_mini_batches == 86
    assert plan.effective_minibatch_size == 384


def test_cpu_yaml_has_no_gpu_backend_switch() -> None:
    for name in ("environment.yaml", "train.yaml", "eval.yaml"):
        value = OmegaConf.load(
            ROOT / "config" / "regular_insert" / "sb3" / "default" / name
        )
        assert "mjlab" not in OmegaConf.to_container(value, resolve=False)


def test_capacity_probe_reports_fastest_safe_full_ppo_run() -> None:
    selected = select_capacity_candidate(
        [
            {
                "num_envs": 128,
                "completed": True,
                "steps_per_second": 1_000,
                "nan_detected": False,
                "invalid_physics": False,
            },
            {
                "num_envs": 256,
                "completed": True,
                "steps_per_second": 1_800,
                "nan_detected": False,
                "invalid_physics": False,
            },
            {
                "num_envs": 512,
                "completed": False,
                "steps_per_second": 2_000,
                "nan_detected": False,
                "invalid_physics": False,
            },
        ]
    )
    assert selected == 256
