from __future__ import annotations

# ruff: noqa: E402

import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

pytest.importorskip("mjlab")


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.mjlab.config import (
    MAX_ITERATIONS,
    NUM_STEPS_PER_ENV,
    derive_training_plan,
    task_calibrated_agent_contract,
    resolved_config,
)
from envs.rl.common.profile import compose_profile
from envs.rl.mjlab.benchmark import select_capacity_candidate
from envs.rl.mjlab.task import make_runner_cfg
from envs.rl.sb3.config import compose_single_arm_config
from envs.tasks import BackendId, resolve_task


def _gpu_config(overrides: list[str] | None = None) -> dict:
    _, source = compose_profile(
        ROOT / "task_config/regular_insert/mjlab/default/train.yaml",
        overrides=overrides or (),
    )
    return resolved_config(source, mode="train")


def _connector_gpu_config(overrides: list[str] | None = None) -> dict:
    _, source = compose_profile(
        ROOT / "task_config/connector_insert/mjlab/usb_a_mjlab_5m/train.yaml",
        overrides=overrides or (),
    )
    return resolved_config(source, mode="train")


def test_cpu_and_gpu_training_configs_are_independent() -> None:
    cpu = compose_single_arm_config("train")
    gpu = _gpu_config()

    assert "mjlab" not in cpu.environment
    assert "runtime" not in cpu
    assert "physics_profile" not in gpu["environment"]
    assert "mjlab" not in gpu["environment"]
    assert "algorithm" not in gpu
    assert gpu["training"] == {"total_timesteps": 20_000_000}


def test_task_calibrated_gpu_recipe_is_fixed_in_code() -> None:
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
    assert contract["recipe_version"] == "mjlab_factory_ppo_v1"
    assert isinstance(runner.logger, dict)
    assert runner.logger["class_name"].endswith(":ForceBenchWandbLogWriter")
    assert runner.logger["global_steps_per_iteration"] == 256 * 128

    disabled = make_runner_cfg(_gpu_config(["logging.mode=disabled"]))
    assert disabled.logger["class_name"].endswith(":ForceBenchNullLogWriter")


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


def test_gpu_backend_rejects_cpu_only_specialized_assets() -> None:
    with pytest.raises(ValueError, match="does not support backend"):
        resolve_task("charger_insert", "charger_z_v1", BackendId.MJLAB)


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
            ROOT / "task_config" / "regular_insert" / "sb3" / "default" / name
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
