from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import compute_norm_stats


class _Dataset(torch.utils.data.Dataset):
    def __len__(self):
        return 10

    def __getitem__(self, index):
        value = np.array([index], dtype=np.float32)
        return {"state": value, "actions": value[None, :]}


def test_stats_loader_keeps_partial_batch_without_jax_sharding(monkeypatch):
    monkeypatch.setattr(
        compute_norm_stats._data_loader,  # noqa: SLF001
        "create_torch_dataset",
        lambda *args, **kwargs: _Dataset(),
    )
    empty_group = SimpleNamespace(inputs=[])
    data_config = SimpleNamespace(
        repo_id="test/dataset",
        repack_transforms=empty_group,
        data_transforms=empty_group,
    )

    loader, num_batches = compute_norm_stats.create_torch_dataloader(
        data_config,
        action_horizon=10,
        batch_size=4,
        model_config=object(),
        num_workers=0,
    )

    assert num_batches == 3
    assert loader._sharding is None  # noqa: SLF001
    assert [batch["state"].shape[0] for batch in loader] == [4, 4, 2]
