from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from benchmark.collection import (
    RolloutWorker,
    resolve_collection_params,
    resolve_expert_paths,
)
from benchmark.config import load_config, validate_collect
from envs.rl.sb3.config import compose_single_arm_config


ROOT = Path(__file__).resolve().parents[2]


def test_resolve_final_sb3_expert_files(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.zip"
    params = tmp_path / "params.yaml"
    vecnormalize = tmp_path / "vecnormalize.pkl"
    for path in (checkpoint, params, vecnormalize):
        path.touch()

    assert resolve_expert_paths(checkpoint) == {
        "checkpoint": checkpoint,
        "params": params,
        "vecnormalize": vecnormalize,
    }


def test_resolve_periodic_sb3_checkpoint_with_run_level_params(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    checkpoint = checkpoint_dir / "model_500000_steps.zip"
    params = run_dir / "params.yaml"
    vecnormalize = checkpoint_dir / "model_vecnormalize_500000_steps.pkl"
    for path in (checkpoint, params, vecnormalize):
        path.touch()

    assert resolve_expert_paths(checkpoint) == {
        "checkpoint": checkpoint,
        "params": params,
        "vecnormalize": vecnormalize,
    }


def test_pi05_collection_uses_checkpoint_reset_randomization(
    tmp_path: Path,
) -> None:
    config = load_config(ROOT / "policy/pi05/configs/collect.yaml")
    validate_collect(config)
    assert config["collection"]["dataset_name"] == (
        "pi05_regular_insert_circle_2mm_socket_reset"
    )
    assert config["collection"]["target_success_episodes"] == 100
    assert config["collection"]["require_ik_convergence"] is True
    assert "environment_reset" not in config["collection"]
    params_path = tmp_path / "params.yaml"
    checkpoint_params = compose_single_arm_config("train")
    OmegaConf.save(checkpoint_params, params_path)

    resolved = resolve_collection_params(
        params_path,
        config["collection"].get("environment_reset"),
    )
    reset = resolved["environment"]["randomization"]["reset"]
    expected = OmegaConf.to_container(
        checkpoint_params.environment.randomization.reset,
        resolve=True,
    )

    assert reset == expected
    assert resolved["environment"]["observation_noise"]["socket_position"][
        "step_noise_std"
    ] == [0.004, 0.004, 0.004]


def test_contract_validation_reset_skips_non_converged_ik() -> None:
    class FakeVec:
        def __init__(self) -> None:
            self.seeds = []

        def seed(self, seed: int) -> None:
            self.seeds.append(seed)

        def reset(self) -> None:
            from envs.tasks.insertion.base import ResetIKConvergenceError

            if len(self.seeds) < 3:
                raise ResetIKConvergenceError

    class FakeRawEnv:
        def __init__(self) -> None:
            self.required_values = []

        def set_reset_ik_convergence_required(self, required: bool) -> None:
            self.required_values.append(required)

    worker = RolloutWorker.__new__(RolloutWorker)
    worker.vec = FakeVec()
    worker.raw_env = FakeRawEnv()
    worker.config = {"collection": {"require_ik_convergence": True}}
    worker._reset_for_contract_validation(100)
    assert worker.vec.seeds == [100, 101, 102]
    assert worker.raw_env.required_values == [True, False, True, False, True, False]
