from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("openpi")

from openpi.training.data_loader import _create_torch_data_loader  # noqa: E402
from openpi.training.data_loader import TorchDataLoader  # noqa: E402
from policy.FTP.config import Ftp1TrainConfig  # noqa: E402
from policy.FTP.config import load_train_config  # noqa: E402
from policy.FTP.ftp1_config import build_train_config  # noqa: E402
from policy.FTP.train_utils import load_ftp1_hpt_checkpoint  # noqa: E402
from policy.FTP.train_utils import save_ftp1_hpt_checkpoint  # noqa: E402
from policy.FTP.train_utils import validate_checkpoint_data_cursor  # noqa: E402


def _make_distributed_loader(
    dataset: torch.utils.data.Dataset,
    *,
    rank: int,
    world_size: int,
    local_batch_size: int,
    num_batches: int,
) -> TorchDataLoader:
    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=42,
        drop_last=True,
    )
    return TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sampler=sampler,
        num_batches=num_batches,
        framework="pytorch",
    )


def test_distributed_sampler_reshuffles_each_epoch() -> None:
    dataset = torch.utils.data.TensorDataset(torch.arange(8))
    loader = _make_distributed_loader(
        dataset,
        rank=0,
        world_size=1,
        local_batch_size=4,
        num_batches=4,
    )

    batches = list(loader)
    first_epoch = torch.cat([batch[0] for batch in batches[:2]]).tolist()
    second_epoch = torch.cat([batch[0] for batch in batches[2:]]).tolist()

    assert sorted(first_epoch) == list(range(8))
    assert sorted(second_epoch) == list(range(8))
    assert first_epoch != second_epoch


def test_distributed_sampler_resume_matches_uninterrupted_batch() -> None:
    dataset = torch.utils.data.TensorDataset(torch.arange(128))
    world_size = 4
    local_batch_size = 4
    batches_per_epoch = 8
    target_step = 19

    for rank in range(world_size):
        uninterrupted = list(
            _make_distributed_loader(
                dataset,
                rank=rank,
                world_size=world_size,
                local_batch_size=local_batch_size,
                num_batches=target_step + 1,
            )
        )[target_step]
        resumed_loader = _make_distributed_loader(
            dataset,
            rank=rank,
            world_size=world_size,
            local_batch_size=local_batch_size,
            num_batches=1,
        )
        resumed_loader.set_epoch(
            target_step // batches_per_epoch,
            batch_offset=target_step % batches_per_epoch,
        )

        resumed = next(iter(resumed_loader))
        torch.testing.assert_close(resumed[0], uninterrupted[0])


def test_ftp1_ddp_loader_passes_config_seed_to_sampler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = torch.utils.data.TensorDataset(torch.arange(80))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)

    loader = _create_torch_data_loader(
        dataset,
        SimpleNamespace(),
        batch_size=16,
        shuffle=True,
        num_batches=None,
        num_workers=0,
        seed=42,
        framework="pytorch",
        domain_batch_split=False,
    )

    sampler = loader._data_loader.torch_loader.sampler
    assert isinstance(sampler, torch.utils.data.distributed.DistributedSampler)
    assert sampler.seed == 42


def test_circle_2mm_ddp_batches_per_epoch_uses_loader_length() -> None:
    dataset = torch.utils.data.TensorDataset(torch.arange(17_603))
    loader = _make_distributed_loader(
        dataset,
        rank=0,
        world_size=4,
        local_batch_size=16,
        num_batches=1,
    )

    assert len(loader.torch_loader) == 275


def test_checkpoint_data_cursor_matches_next_training_batch() -> None:
    config = SimpleNamespace(batch_size=64, seed=42)
    metadata = {
        "global_step": 1_000,
        "data_cursor": {
            "batches_per_epoch": 275,
            "next_epoch": 3,
            "next_batch_offset": 175,
            "world_size": 4,
            "global_batch_size": 64,
            "sampler_seed": 42,
        },
    }

    validate_checkpoint_data_cursor(
        metadata,
        config=config,
        batches_per_epoch=275,
        world_size=4,
    )


def test_resume_config_skips_base_checkpoint_initialization() -> None:
    payload = load_train_config(
        ROOT / "policy/FTP/configs/train_circle_2mm.yaml"
    ).model_dump()
    payload["training"]["resume"] = True
    resumed = Ftp1TrainConfig.model_validate(payload)

    upstream = build_train_config(
        resumed,
        world_size=4,
        num_workers=0,
        val_num_workers=0,
    )

    assert upstream.resume is True
    assert upstream.pytorch_weight_path is None


def test_checkpoint_data_cursor_rejects_resume_contract_drift() -> None:
    config = SimpleNamespace(batch_size=64, seed=42)
    metadata = {
        "global_step": 1_000,
        "data_cursor": {
            "batches_per_epoch": 276,
            "next_epoch": 3,
            "next_batch_offset": 172,
            "world_size": 4,
            "global_batch_size": 64,
            "sampler_seed": 42,
        },
    }

    with pytest.raises(ValueError, match="batches_per_epoch"):
        validate_checkpoint_data_cursor(
            metadata,
            config=config,
            batches_per_epoch=275,
            world_size=4,
        )


def test_legacy_checkpoint_without_data_cursor_remains_loadable() -> None:
    validate_checkpoint_data_cursor(
        {"global_step": 1_000},
        config=SimpleNamespace(batch_size=64, seed=42),
        batches_per_epoch=275,
        world_size=4,
    )


def test_checkpoint_persists_ddp_data_cursor(tmp_path: Path) -> None:
    config = dataclasses.replace(
        build_train_config(
            world_size=4,
            num_workers=0,
            val_num_workers=0,
        ),
        save_interval=1,
        num_train_steps=1,
        keep_period=None,
        keep_recent=1,
        wandb_enabled=False,
        ema_decay=None,
    )
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    cursor = {
        "batches_per_epoch": 275,
        "next_epoch": 0,
        "next_batch_offset": 1,
        "world_size": 4,
        "global_batch_size": 64,
        "sampler_seed": 42,
    }

    save_ftp1_hpt_checkpoint(
        model,
        optimizer,
        1,
        config,
        True,
        SimpleNamespace(repo_id=None),
        checkpoint_dir=tmp_path,
        data_cursor=cursor,
    )

    metadata = torch.load(
        tmp_path / "1/metadata.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert metadata["global_step"] == 1
    assert metadata["data_cursor"] == cursor


def test_resume_cursor_drift_fails_before_loading_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "1000"
    checkpoint.mkdir()
    torch.save(
        {
            "global_step": 1_000,
            "data_cursor": {
                "batches_per_epoch": 276,
                "next_epoch": 3,
                "next_batch_offset": 172,
                "world_size": 1,
                "global_batch_size": 64,
                "sampler_seed": 42,
            },
        },
        checkpoint / "metadata.pt",
    )

    def fail_if_called(*_args, **_kwargs) -> None:
        pytest.fail("model state was loaded before validating the data cursor")

    monkeypatch.setattr(
        "policy.FTP.train_utils._load_ftp1_model_weights",
        fail_if_called,
    )
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())

    with pytest.raises(ValueError, match="batches_per_epoch"):
        load_ftp1_hpt_checkpoint(
            model,
            optimizer,
            tmp_path,
            torch.device("cpu"),
            global_step=1_000,
            config=SimpleNamespace(batch_size=64, seed=42),
            batches_per_epoch=275,
        )
