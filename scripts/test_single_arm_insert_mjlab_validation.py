from __future__ import annotations

# ruff: noqa: E402

import json
import sys
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir

pytest.importorskip("mjlab")


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))
sys.path.insert(0, str(ROOT / "scripts"))

from dexjoco.training.mjlab.config import (
    config_fingerprint,
    resolved_config,
)
from dexjoco.training.mjlab.runner import (
    ForceBenchOnPolicyRunner,
    _AcceptanceReached,
)
from eval_single_arm_insert_mjlab import _episode_summary
from render_single_arm_insert_mjlab import _resolve_camera_name


def _config() -> dict:
    with initialize_config_dir(
        version_base="1.3",
        config_dir=str(ROOT / "configs" / "single_arm_insert_mjlab"),
    ):
        source = compose(config_name="train")
    return resolved_config(source, mode="train")


def test_gpu_episode_summary_reports_exact_counts() -> None:
    summary = _episode_summary(
        [
            {
                "return": 1.0,
                "length": 10,
                "success": True,
                "invalid_physics": False,
                "completed": True,
            },
            {
                "return": 3.0,
                "length": 20,
                "success": False,
                "invalid_physics": True,
                "completed": True,
            },
        ]
    )

    assert summary["successes"] == 1
    assert summary["success_rate"] == 0.5
    assert summary["invalid_physics_rate"] == 0.5
    assert summary["mean_episode_return"] == 2.0


def test_acceptance_requires_target_completion_and_valid_physics() -> None:
    runner = object.__new__(ForceBenchOnPolicyRunner)
    runner.forcebench_config = {"evaluation": _config()["evaluation"]}
    passing = {
        "success_rate": 0.835,
        "completed_rate": 1.0,
        "invalid_physics_episodes": 0,
    }
    assert runner._passes_acceptance(passing)
    assert not runner._passes_acceptance({**passing, "success_rate": 0.834})
    assert not runner._passes_acceptance({**passing, "completed_rate": 0.999})
    assert not runner._passes_acceptance({**passing, "invalid_physics_episodes": 1})


def test_screening_schedule_aligns_with_stock_runner_checkpoint_indices() -> None:
    runner = object.__new__(ForceBenchOnPolicyRunner)
    runner.forcebench_config = {"evaluation": _config()["evaluation"]}
    runner.env = type("Env", (), {"num_envs": 256})()
    runner.cfg = {"num_steps_per_env": 128, "save_interval": 4}
    runner.gpu_world_size = 4
    runner._target_iterations = 229
    assert not runner._should_evaluate(0)
    assert runner._should_evaluate(8)
    assert runner._should_evaluate(16)
    assert runner._should_evaluate(24)
    assert not runner._should_evaluate(12)


def test_gpu_eval_promotes_only_the_strongest_checkpoint(tmp_path: Path) -> None:
    runner = object.__new__(ForceBenchOnPolicyRunner)
    runner._run_dir = tmp_path
    first = tmp_path / "model_1.pt"
    second = tmp_path / "model_2.pt"
    first.touch()
    second.touch()
    summary_path = tmp_path / "summary.json"

    first_summary = {"success_rate": 0.8, "mean_episode_return": 10.0}
    assert runner._promote_best(first, summary_path, first_summary)
    assert (tmp_path / "best_model.pt").resolve() == first.resolve()

    second_summary = {"success_rate": 0.7, "mean_episode_return": 20.0}
    assert not runner._promote_best(second, summary_path, second_summary)
    assert (tmp_path / "best_model.pt").resolve() == first.resolve()


def test_resume_fingerprint_covers_world_size_and_task_contract() -> None:
    config = _config()
    baseline = config_fingerprint(config, world_size=4)
    assert baseline != config_fingerprint(config, world_size=2)
    config["environment"]["reward"]["tacinsert"]["xy_dist_scale"] += 0.1
    assert baseline != config_fingerprint(config, world_size=4)


def test_gpu_video_resolves_entity_prefixed_camera_aliases() -> None:
    class Camera:
        def __init__(self, name):
            self.name = name

    class Model:
        names = ("task/front", "task/handcam_rgb")
        ncam = len(names)

        def camera(self, index):
            return Camera(self.names[index])

    class Simulation:
        mj_model = Model()

    class Environment:
        sim = Simulation()

    environment = Environment()
    assert _resolve_camera_name(environment, "front") == "task/front"
    assert _resolve_camera_name(environment, "wrist") == "task/handcam_rgb"


def test_atomic_json_never_leaves_a_partial_target(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    ForceBenchOnPolicyRunner._atomic_json(path, {"success_rate": 0.9})
    assert json.loads(path.read_text(encoding="utf-8")) == {"success_rate": 0.9}
    assert not list(tmp_path.glob(".*.tmp"))


def test_acceptance_marker_stops_every_distributed_rank_at_log_boundary(
    tmp_path: Path,
) -> None:
    calls: list[int] = []
    runner = object.__new__(ForceBenchOnPolicyRunner)
    runner.gpu_world_size = 4
    runner._run_dir = tmp_path
    runner.logger = type("Logger", (), {"log": lambda self: calls.append(1)})()
    runner._protect_distributed_acceptance_stop()

    runner.logger.log()
    (tmp_path / "acceptance.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(_AcceptanceReached):
        runner.logger.log()
    assert calls == [1, 1]


def test_layer_norm_recurrent_model_preserves_batch_shape() -> None:
    from dexjoco.training.mjlab.model import LayerNormRNNModel

    assert issubclass(LayerNormRNNModel, torch.nn.Module)


def test_recurrent_model_uses_sb3_orthogonal_mlp_gains() -> None:
    from tensordict import TensorDict

    from dexjoco.training.mjlab.model import LayerNormRNNModel

    observations = TensorDict(
        {"actor": torch.zeros(4, 3)}, batch_size=[4]
    )
    model = LayerNormRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        2,
        hidden_dims=(8, 4),
        rnn_hidden_dim=6,
        output_init_gain=0.01,
    )
    linear_layers = [
        module for module in model.mlp if isinstance(module, torch.nn.Linear)
    ]
    assert linear_layers[0].weight.norm().item() == pytest.approx(12**0.5)
    assert linear_layers[1].weight.norm().item() == pytest.approx(8**0.5)
    assert linear_layers[-1].weight.norm().item() == pytest.approx(2**0.5 * 0.01)
    assert all(torch.count_nonzero(layer.bias) == 0 for layer in linear_layers)
