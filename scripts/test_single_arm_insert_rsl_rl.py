import math
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

from dexjoco.training.rsl_rl import (  # noqa: E402
    build_rsl_rl_config,
    cuda_visible_device_for_rank,
    resolve_distributed_context,
    resolve_resume_checkpoint,
    select_rank_device,
)
from dexjoco.training.single_arm_insert_config import (  # noqa: E402
    compose_single_arm_config,
)


def _gpu_config():
    return compose_single_arm_config(
        "train",
        overrides=["simulation.backend=mjx_warp"],
    )


def test_rsl_rl_config_maps_recurrent_asymmetric_ppo_settings():
    cfg = _gpu_config()

    result = build_rsl_rl_config(cfg)

    assert result["obs_groups"] == {
        "policy": ["state"],
        "critic": ["privileged_state"],
    }
    assert result["policy"]["class_name"] == "DexJocoActorCriticRecurrent"
    assert result["policy"]["rnn_hidden_dim"] == 1024
    assert result["policy"]["rnn_num_layers"] == 2
    assert result["policy"]["actor_hidden_dims"] == [512, 128, 64]
    assert result["policy"]["critic_hidden_dims"] == [512, 128, 64]
    assert result["policy"]["actor_obs_normalization"] is True
    assert result["policy"]["critic_obs_normalization"] is True
    assert result["policy"]["layer_norm"] is True
    assert result["policy"]["clip_obs"] == 5.0
    assert result["reward_normalization"] is True
    assert result["clip_reward"] == float("inf")
    assert result["algorithm"]["schedule"] == "adaptive"
    assert result["algorithm"]["desired_kl"] == 0.008
    assert result["algorithm"]["class_name"] == "DexJocoPPO"
    assert result["algorithm"]["min_learning_rate"] == 1.0e-5
    assert result["algorithm"]["max_learning_rate"] == 3.0e-4
    assert result["algorithm"]["num_mini_batches"] == 8
    assert result["algorithm"]["gamma"] == 0.995
    assert result["algorithm"]["lam"] == 0.95


def test_iteration_and_checkpoint_intervals_use_global_rollout_size():
    cfg = _gpu_config()

    result = build_rsl_rl_config(cfg)

    samples_per_iteration = 4096 * 4 * 128
    assert result["num_steps_per_env"] == 128
    assert result["max_iterations"] == math.ceil(30_000_000 / samples_per_iteration)
    assert result["save_interval"] == max(
        1,
        math.ceil(500_000 / samples_per_iteration),
    )
    assert result["global_rollout_size"] == samples_per_iteration
    assert result["local_minibatch_size"] == 4096 * 128 // 8
    assert result["global_minibatch_size"] == samples_per_iteration // 8
    assert result["logger"] == "none"


def test_recurrent_minibatches_must_divide_per_device_environment_count():
    cfg = _gpu_config()
    OmegaConf.update(cfg, "simulation.gpu.num_envs_per_device", 10)

    with pytest.raises(ValueError, match="num_envs_per_device"):
        build_rsl_rl_config(cfg)


def test_distributed_context_maps_torchrun_rank_to_local_device():
    cfg = _gpu_config()

    context = resolve_distributed_context(
        cfg,
        environ={"WORLD_SIZE": "4", "LOCAL_RANK": "2", "RANK": "2"},
    )

    assert context.world_size == 4
    assert context.local_rank == 2
    assert context.global_rank == 2
    assert context.device == "cuda:2"
    assert context.device_rank == 2
    assert context.is_primary is False


def test_distributed_world_size_must_match_configured_devices():
    cfg = _gpu_config()

    with pytest.raises(ValueError, match="WORLD_SIZE"):
        resolve_distributed_context(
            cfg,
            environ={"WORLD_SIZE": "2", "LOCAL_RANK": "0", "RANK": "0"},
        )


def test_rank_device_selection_places_each_worker_on_its_own_jax_device():
    cfg = _gpu_config()
    context = resolve_distributed_context(
        cfg,
        environ={"WORLD_SIZE": "4", "LOCAL_RANK": "3", "RANK": "3"},
    )

    assert select_rank_device(context, ["gpu0", "gpu1", "gpu2", "gpu3"]) == "gpu3"


def test_cuda_worker_selects_rank_from_parent_visible_device_list():
    cfg = _gpu_config()
    context = resolve_distributed_context(
        cfg,
        environ={"WORLD_SIZE": "4", "LOCAL_RANK": "2", "RANK": "2"},
    )

    assert cuda_visible_device_for_rank(context, "7,5,3,1") == "3"
    assert cuda_visible_device_for_rank(context, None) == "2"


def test_multi_gpu_worker_rejects_single_shared_visible_device():
    cfg = _gpu_config()
    context = resolve_distributed_context(
        cfg,
        environ={"WORLD_SIZE": "4", "LOCAL_RANK": "2", "RANK": "2"},
    )

    with pytest.raises(ValueError, match="only one CUDA_VISIBLE_DEVICES"):
        cuda_visible_device_for_rank(context, "0")


def test_rank_device_selection_accepts_a_single_isolated_jax_device():
    cfg = _gpu_config()
    context = resolve_distributed_context(
        cfg,
        environ={"WORLD_SIZE": "4", "LOCAL_RANK": "3", "RANK": "3"},
    )

    assert select_rank_device(context, ["isolated_gpu3"]) == "isolated_gpu3"


def test_rank_device_selection_rejects_missing_visible_devices():
    cfg = _gpu_config()
    context = resolve_distributed_context(
        cfg,
        environ={"WORLD_SIZE": "4", "LOCAL_RANK": "3", "RANK": "3"},
    )

    with pytest.raises(RuntimeError, match="visible GPU"):
        select_rank_device(context, [])


def test_resume_selects_latest_numeric_checkpoint_inside_run_dir(tmp_path):
    cfg = _gpu_config()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "model_2.pt").touch()
    expected = run_dir / "model_10.pt"
    expected.touch()
    OmegaConf.update(cfg, "run.dir", str(run_dir))
    OmegaConf.update(cfg, "run.resume", True)

    assert resolve_resume_checkpoint(cfg) == expected.resolve()


def test_resume_rejects_checkpoint_outside_run_dir(tmp_path):
    cfg = _gpu_config()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    outside = tmp_path / "model_1.pt"
    outside.touch()
    OmegaConf.update(cfg, "run.dir", str(run_dir))
    OmegaConf.update(cfg, "run.resume", True)
    OmegaConf.update(cfg, "run.resume_checkpoint", str(outside))

    with pytest.raises(ValueError, match="inside run.dir"):
        resolve_resume_checkpoint(cfg)
