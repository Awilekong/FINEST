from __future__ import annotations

import argparse
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import safetensors


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
torch = pytest.importorskip("torch")
pytest.importorskip("openpi")

from policy.pi05.checkpoint import CheckpointPolicy  # noqa: E402
from policy.pi05.checkpoint import ManagedCheckpointIO  # noqa: E402
from policy.pi05.checkpoint import _gather_rng_states  # noqa: E402
from policy.pi05.checkpoint import latest_checkpoint_step  # noqa: E402
from policy.pi05.checkpoint import select_latest_checkpoint  # noqa: E402
from policy.pi05.checkpoint import validate_checkpoint  # noqa: E402
from policy.pi05.config import Pi05TrainConfig  # noqa: E402
from policy.pi05.config import load_train_config  # noqa: E402
from policy.pi05.train import _checkpoint_directory  # noqa: E402
from policy.pi05.train import _apply_overrides  # noqa: E402
from policy.pi05.train import _configure_prepared_run  # noqa: E402
from policy.pi05.train import _disable_rank_local_overwrite  # noqa: E402
from policy.pi05.train import _prepare_run_directory  # noqa: E402
from openpi.training import data_loader as openpi_data_loader  # noqa: E402


@dataclass(frozen=True)
class _TestConfig:
    checkpoint_dir: Path
    ema_decay: float | None = None
    ema_rank: int = 0
    save_interval: int = 1
    num_train_steps: int = 4
    keep_period: int | None = 3
    wandb_enabled: bool = False


@dataclass(frozen=True)
class _ResumeConfig:
    checkpoint_dir: Path
    seed: int = 42
    batch_size: int = 8
    save_interval: int = 1
    num_train_steps: int = 4
    log_interval: int = 1
    keep_period: int | None = None
    overwrite: bool = False
    resume: bool = False
    wandb_enabled: bool = False
    ema_rank: int = 0
    contract_value: str = "stable"


def test_distributed_rng_states_are_gathered_on_a_cpu_process_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cpu_group = object()
    gathered_call = {}
    group_calls = {}

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def new_group(*, backend):
        group_calls["backend"] = backend
        return cpu_group

    monkeypatch.setattr(torch.distributed, "new_group", new_group)
    monkeypatch.setattr(
        torch.distributed,
        "get_world_size",
        lambda group=None: 2,
    )
    monkeypatch.setattr(
        torch.distributed,
        "get_rank",
        lambda group=None: 1,
    )

    def gather_object(local_state, gathered, *, dst, group) -> None:
        gathered_call.update(dst=dst, group=group)
        gathered[:] = [local_state, local_state]

    monkeypatch.setattr(torch.distributed, "gather_object", gather_object)

    def destroy_process_group(group) -> None:
        group_calls["destroyed"] = group

    monkeypatch.setattr(
        torch.distributed,
        "destroy_process_group",
        destroy_process_group,
    )

    states = _gather_rng_states(destination_rank=1)

    assert states is not None
    assert len(states) == 2
    assert gathered_call == {"dst": 1, "group": cpu_group}
    assert group_calls == {"backend": "gloo", "destroyed": cpu_group}


def test_managed_checkpoint_is_atomic_bounded_and_restorable(tmp_path) -> None:
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    optimizer.zero_grad()
    model(torch.ones(1, 3)).sum().backward()
    optimizer.step()
    expected = {
        key: value.detach().clone() for key, value in model.state_dict().items()
    }
    manager = ManagedCheckpointIO(CheckpointPolicy(max_to_keep=2))
    data_config = SimpleNamespace(norm_stats=None, asset_id=None)
    config = _TestConfig(checkpoint_dir=tmp_path)

    for step in range(1, 5):
        manager.save(model, optimizer, step, config, True, data_config)

    assert sorted(path.name for path in tmp_path.iterdir()) == ["3", "4"]
    (tmp_path / "5").mkdir()
    assert latest_checkpoint_step(tmp_path) == 4

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    restored_step = manager.load(model, optimizer, tmp_path, torch.device("cpu"))
    assert restored_step == 4
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, expected[key])


def test_ema_checkpoint_separates_inference_and_resume_weights(tmp_path) -> None:
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    optimizer.zero_grad()
    model(torch.ones(1, 3)).sum().backward()
    optimizer.step()
    ema_model = torch.nn.Linear(3, 2).float().requires_grad_(False)
    with torch.no_grad():
        ema_model.weight.fill_(7.0)
        ema_model.bias.fill_(8.0)
    expected_online = {
        key: value.detach().clone() for key, value in model.state_dict().items()
    }
    expected_ema = {
        key: value.detach().clone() for key, value in ema_model.state_dict().items()
    }
    manager = ManagedCheckpointIO(CheckpointPolicy(max_to_keep=1))
    data_config = SimpleNamespace(norm_stats=None, asset_id=None)
    config = replace(_TestConfig(checkpoint_dir=tmp_path), ema_decay=0.999)

    manager.save(
        model,
        optimizer,
        1,
        config,
        True,
        data_config,
        ema_model=ema_model,
    )

    checkpoint = tmp_path / "1"
    assert (checkpoint / "model.safetensors").is_file()
    assert (checkpoint / "train_model.safetensors").is_file()
    metadata = validate_checkpoint(checkpoint)
    assert metadata["ema"] == {
        "decay": 0.999,
        "dtype": "float32",
        "owner_rank": 0,
        "inference_weights": "model.safetensors",
        "training_weights": "train_model.safetensors",
    }
    with safetensors.safe_open(
        checkpoint / "model.safetensors",
        framework="pt",
        device="cpu",
    ) as weights:
        assert {weights.get_tensor(key).dtype for key in weights.keys()} == {
            torch.float32
        }

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        for parameter in ema_model.parameters():
            parameter.zero_()
    assert manager.load(
        model,
        optimizer,
        tmp_path,
        torch.device("cpu"),
        ema_model=ema_model,
    ) == 1
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, expected_online[key])
    for key, value in ema_model.state_dict().items():
        torch.testing.assert_close(value, expected_ema[key])


def test_checkpoint_manifest_rejects_latest_corruption_and_falls_back(
    tmp_path,
) -> None:
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    manager = ManagedCheckpointIO(CheckpointPolicy(max_to_keep=3))
    data_config = SimpleNamespace(norm_stats=None, asset_id=None)
    config = _TestConfig(checkpoint_dir=tmp_path)

    manager.save(model, optimizer, 1, config, True, data_config)
    manager.save(model, optimizer, 2, config, True, data_config)

    assert (tmp_path / "2/checkpoint_manifest.json").is_file()
    assert (tmp_path / "2/COMMITTED").is_file()
    (tmp_path / "2/optimizer.pt").write_bytes(b"incomplete")
    (tmp_path / "3").mkdir()
    (tmp_path / "tmp_4_interrupted").mkdir()

    step, failures = select_latest_checkpoint(tmp_path)
    assert step == 1
    assert set(failures) == {2, 3}


def test_legacy_checkpoint_without_commit_manifest_remains_loadable(tmp_path) -> None:
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    manager = ManagedCheckpointIO(CheckpointPolicy(max_to_keep=1))
    data_config = SimpleNamespace(norm_stats=None, asset_id=None)
    config = _TestConfig(checkpoint_dir=tmp_path)

    manager.save(model, optimizer, 1, config, True, data_config)
    (tmp_path / "1/checkpoint_manifest.json").unlink()
    (tmp_path / "1/COMMITTED").unlink()

    assert validate_checkpoint(tmp_path / "1")["global_step"] == 1
    assert latest_checkpoint_step(tmp_path) == 1


def test_managed_checkpoint_saves_exact_final_step(tmp_path) -> None:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    manager = ManagedCheckpointIO(CheckpointPolicy(max_to_keep=1))
    data_config = SimpleNamespace(norm_stats=None, asset_id=None)
    config = replace(
        _TestConfig(checkpoint_dir=tmp_path),
        save_interval=100,
    )

    for step in range(1, config.num_train_steps + 1):
        manager.save(model, optimizer, step, config, True, data_config)

    assert latest_checkpoint_step(tmp_path) == config.num_train_steps
    assert sorted(path.name for path in tmp_path.iterdir()) == ["4"]


def test_managed_checkpoint_restores_random_states(tmp_path) -> None:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    manager = ManagedCheckpointIO(CheckpointPolicy(max_to_keep=1))
    data_config = SimpleNamespace(norm_stats=None, asset_id=None)
    config = _TestConfig(checkpoint_dir=tmp_path)

    torch.manual_seed(42)
    np.random.seed(42)
    manager.save(model, optimizer, 1, config, True, data_config)
    expected_torch = torch.rand(4)
    expected_numpy = np.random.rand(4)

    torch.manual_seed(7)
    np.random.seed(7)
    manager.load(model, optimizer, tmp_path, torch.device("cpu"))

    torch.testing.assert_close(torch.rand(4), expected_torch)
    np.testing.assert_array_equal(np.random.rand(4), expected_numpy)


def test_managed_checkpoint_validates_and_restores_next_data_cursor(tmp_path) -> None:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    optimizer.zero_grad()
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    manager = ManagedCheckpointIO(CheckpointPolicy(max_to_keep=1))
    data_config = SimpleNamespace(norm_stats=None, asset_id=None)
    config = _ResumeConfig(checkpoint_dir=tmp_path)
    cursor = {
        "batches_per_epoch": 3,
        "next_epoch": 0,
        "next_batch_offset": 1,
        "world_size": 1,
        "global_batch_size": config.batch_size,
        "sampler_seed": config.seed,
    }
    manager.save(
        model,
        optimizer,
        1,
        config,
        True,
        data_config,
        data_cursor=cursor,
    )

    resumed = replace(config, resume=True, num_train_steps=10)
    assert manager.load(
        model,
        optimizer,
        tmp_path,
        torch.device("cpu"),
        config=resumed,
        batches_per_epoch=3,
    ) == 1
    with pytest.raises(ValueError, match="data cursor"):
        manager.load(
            model,
            optimizer,
            tmp_path,
            torch.device("cpu"),
            config=resumed,
            batches_per_epoch=4,
        )


def test_distributed_restore_loads_once_on_its_rank_and_barriers_each_turn(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    manager = ManagedCheckpointIO(CheckpointPolicy(max_to_keep=1))
    data_config = SimpleNamespace(norm_stats=None, asset_id=None)
    config = _TestConfig(checkpoint_dir=tmp_path)
    manager.save(model, optimizer, 1, config, True, data_config)

    metadata_path = tmp_path / "1/metadata.pt"
    metadata = torch.load(metadata_path, map_location="cpu", weights_only=False)
    metadata["rng_states"] = None
    torch.save(metadata, metadata_path)
    (tmp_path / "1/checkpoint_manifest.json").unlink()
    (tmp_path / "1/COMMITTED").unlink()

    barrier_calls = []
    model_loads = []
    original_load_model = torch.nn.Module.load_state_dict
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 2)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(
        torch.distributed,
        "barrier",
        lambda: barrier_calls.append(True),
    )

    def track_model_load(module, state_dict, *args, **kwargs):
        model_loads.append(True)
        return original_load_model(module, state_dict, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "load_state_dict", track_model_load)

    assert manager.load(
        model,
        optimizer,
        tmp_path,
        torch.device("cpu"),
    ) == 1
    assert len(model_loads) == 1
    assert len(barrier_calls) == 4


def test_eight_rank_loader_resume_matches_uninterrupted_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(openpi_data_loader.jax, "process_count", lambda: 1)
    dataset = torch.utils.data.TensorDataset(torch.arange(2048))
    world_size = 8
    local_batch_size = 32
    target_step = 19
    batches_per_epoch = 8

    def make_loader(num_batches: int, rank: int):
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=42,
            drop_last=True,
        )
        return openpi_data_loader.TorchDataLoader(
            dataset,
            local_batch_size=local_batch_size,
            sampler=sampler,
            num_batches=num_batches,
            framework="pytorch",
        )

    for rank in range(world_size):
        uninterrupted = list(make_loader(target_step + 1, rank))[target_step]
        resumed_loader = make_loader(1, rank)
        resumed_loader.set_epoch(
            target_step // batches_per_epoch,
            batch_offset=target_step % batches_per_epoch,
        )
        resumed = next(iter(resumed_loader))

        torch.testing.assert_close(resumed[0], uninterrupted[0])


def test_managed_checkpoint_can_disable_all_saves(tmp_path) -> None:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    manager = ManagedCheckpointIO(CheckpointPolicy(max_to_keep=1, enabled=False))
    data_config = SimpleNamespace(norm_stats=None, asset_id=None)
    config = replace(
        _TestConfig(checkpoint_dir=tmp_path),
        save_interval=1,
    )

    for step in range(1, config.num_train_steps + 1):
        manager.save(model, optimizer, step, config, True, data_config)

    assert list(tmp_path.iterdir()) == []


def test_pi05_cli_can_enable_wandb_and_disable_checkpoints() -> None:
    config = load_train_config(ROOT / "policy/pi05/configs/train_smoke.yaml")
    args = argparse.Namespace(
        experiment_name="two_gpu_5step_wandb_no_ckpt_smoke",
        base_checkpoint=None,
        checkpoint_base_dir=None,
        num_train_steps=5,
        global_batch_size=128,
        wandb=True,
        no_wandb=False,
        no_checkpoint=True,
        resume=False,
        overwrite=False,
    )

    overridden = _apply_overrides(config, args)

    assert overridden.experiment.name == "two_gpu_5step_wandb_no_ckpt_smoke"
    assert overridden.training.num_train_steps == 5
    assert overridden.optimization.global_batch_size == 128
    assert overridden.training.wandb_enabled is True
    assert overridden.training.checkpoint_enabled is False


def test_pi05_cli_can_disable_formal_config_wandb() -> None:
    config = load_train_config(ROOT / "policy/pi05/configs/train_8gpu.yaml")
    args = argparse.Namespace(
        experiment_name=None,
        base_checkpoint=None,
        checkpoint_base_dir=None,
        num_train_steps=1,
        global_batch_size=16,
        wandb=False,
        no_wandb=True,
        no_checkpoint=True,
        resume=False,
        overwrite=False,
    )

    overridden = _apply_overrides(config, args)

    assert overridden.optimization.global_batch_size == 16
    assert overridden.training.num_train_steps == 1
    assert overridden.training.wandb_enabled is False
    assert overridden.training.checkpoint_enabled is False


def test_run_directory_overwrite_is_prepared_once_before_ddp(tmp_path) -> None:
    payload = load_train_config(
        ROOT / "policy/pi05/configs/train_smoke.yaml"
    ).model_dump()
    payload["training"]["checkpoint_base_dir"] = str(tmp_path)
    config = Pi05TrainConfig.model_validate(payload)
    checkpoint_dir = _checkpoint_directory(config)
    checkpoint_dir.mkdir(parents=True)
    stale = checkpoint_dir / "stale"
    stale.write_text("old", encoding="utf-8")

    assert _prepare_run_directory(config) == checkpoint_dir
    assert checkpoint_dir.is_dir()
    assert not stale.exists()

    rank_config = _disable_rank_local_overwrite(config)
    assert rank_config.training.overwrite is False
    assert rank_config.training.resume is False


def test_resume_starts_fresh_only_when_no_checkpoint_candidate_exists(
    tmp_path,
) -> None:
    payload = load_train_config(
        ROOT / "policy/pi05/configs/train_smoke.yaml"
    ).model_dump()
    payload["training"]["checkpoint_base_dir"] = str(tmp_path)
    payload["training"]["overwrite"] = False
    payload["training"]["resume"] = True
    config = Pi05TrainConfig.model_validate(payload)

    checkpoint_dir = _prepare_run_directory(config)
    rank_config, resume_step = _configure_prepared_run(config)

    assert checkpoint_dir.is_dir()
    assert resume_step is None
    assert rank_config.training.resume is False


def test_prepare_resume_pins_latest_valid_checkpoint_after_fallback(
    tmp_path,
) -> None:
    payload = load_train_config(
        ROOT / "policy/pi05/configs/train_smoke.yaml"
    ).model_dump()
    payload["training"]["checkpoint_base_dir"] = str(tmp_path)
    payload["training"]["overwrite"] = False
    payload["training"]["resume"] = True
    config = Pi05TrainConfig.model_validate(payload)
    checkpoint_dir = _checkpoint_directory(config)
    checkpoint_dir.mkdir(parents=True)

    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    manager = ManagedCheckpointIO(CheckpointPolicy(max_to_keep=3))
    data_config = SimpleNamespace(norm_stats=None, asset_id=None)
    save_config = _TestConfig(checkpoint_dir=checkpoint_dir)
    manager.save(model, optimizer, 1, save_config, True, data_config)
    manager.save(model, optimizer, 2, save_config, True, data_config)
    (checkpoint_dir / "2/optimizer.pt").write_bytes(b"incomplete")

    _prepare_run_directory(config)
    rank_config, resume_step = _configure_prepared_run(config)

    assert resume_step == 1
    assert rank_config.training.resume is True


def test_resume_from_config_directory_selects_latest_checkpoint(tmp_path) -> None:
    payload = load_train_config(
        ROOT / "policy/pi05/configs/train_smoke.yaml"
    ).model_dump()
    payload["training"]["checkpoint_base_dir"] = str(tmp_path)
    payload["training"]["overwrite"] = False
    payload["training"]["resume"] = True
    config = Pi05TrainConfig.model_validate(payload)
    checkpoint_dir = _checkpoint_directory(config)
    checkpoint_dir.mkdir(parents=True)

    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    manager = ManagedCheckpointIO(CheckpointPolicy(max_to_keep=3))
    data_config = SimpleNamespace(norm_stats=None, asset_id=None)
    save_config = _TestConfig(checkpoint_dir=checkpoint_dir)
    manager.save(model, optimizer, 1, save_config, True, data_config)
    manager.save(model, optimizer, 2, save_config, True, data_config)

    selected_dir = _prepare_run_directory(
        config,
        resume_from=checkpoint_dir.parent,
    )
    rank_config, resume_step = _configure_prepared_run(config)

    assert selected_dir == checkpoint_dir
    assert resume_step == 2
    assert rank_config.training.resume is True


def test_resume_from_rejects_an_unrelated_directory(tmp_path) -> None:
    payload = load_train_config(
        ROOT / "policy/pi05/configs/train_smoke.yaml"
    ).model_dump()
    payload["training"]["checkpoint_base_dir"] = str(tmp_path)
    payload["training"]["overwrite"] = False
    payload["training"]["resume"] = True
    config = Pi05TrainConfig.model_validate(payload)

    with pytest.raises(ValueError, match="configured checkpoint or config directory"):
        _prepare_run_directory(config, resume_from=tmp_path / "unrelated")
