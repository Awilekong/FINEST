import dataclasses

import jax
import torch

from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader


def test_torch_data_loader():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 16)

    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=4,
        num_batches=2,
    )
    batches = list(loader)

    assert len(batches) == 2
    for batch in batches:
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_torch_data_loader_infinite():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 4)

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4)
    data_iter = iter(loader)

    for _ in range(10):
        _ = next(data_iter)


def test_torch_data_loader_reshuffles_distributed_sampler_each_epoch():
    dataset = torch.utils.data.TensorDataset(torch.arange(8))
    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset,
        num_replicas=1,
        rank=0,
        shuffle=True,
        seed=42,
    )
    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=4,
        sampler=sampler,
        num_batches=4,
        framework="pytorch",
    )

    batches = list(loader)
    first_epoch = torch.cat([batch[0] for batch in batches[:2]]).tolist()
    second_epoch = torch.cat([batch[0] for batch in batches[2:]]).tolist()

    assert sorted(first_epoch) == list(range(8))
    assert sorted(second_epoch) == list(range(8))
    assert first_epoch != second_epoch


def test_torch_data_loader_resumes_at_epoch_batch_offset():
    dataset = torch.utils.data.TensorDataset(torch.arange(16))

    def make_loader(num_batches):
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset,
            num_replicas=1,
            rank=0,
            shuffle=True,
            seed=42,
        )
        return _data_loader.TorchDataLoader(
            dataset,
            local_batch_size=4,
            sampler=sampler,
            num_batches=num_batches,
            framework="pytorch",
        )

    uninterrupted_batches = list(make_loader(num_batches=7))
    resumed_loader = make_loader(num_batches=1)
    resumed_loader.set_epoch(1, batch_offset=2)
    resumed_batch = next(iter(resumed_loader))

    torch.testing.assert_close(resumed_batch[0], uninterrupted_batches[6][0])


def test_torch_data_loader_parallel():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 10)

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4, num_batches=2, num_workers=2)
    batches = list(loader)

    assert len(batches) == 2

    for batch in batches:
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_torch_data_loader_keeps_partial_batch_when_requested():
    dataset = torch.utils.data.TensorDataset(torch.arange(10))
    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=4,
        num_batches=3,
        drop_last=False,
        framework="pytorch",
    )

    assert [batch[0].shape[0] for batch in loader] == [4, 4, 2]


def test_with_fake_dataset():
    config = _config.get_config("debug")

    loader = _data_loader.create_data_loader(config, skip_norm_stats=True, num_batches=2)
    batches = list(loader)

    assert len(batches) == 2

    for batch in batches:
        assert all(x.shape[0] == config.batch_size for x in jax.tree.leaves(batch))

    for _, actions in batches:
        assert actions.shape == (config.batch_size, config.model.action_horizon, config.model.action_dim)


def test_with_real_dataset():
    config = _config.get_config("pi0_aloha_sim")
    config = dataclasses.replace(config, batch_size=4)

    loader = _data_loader.create_data_loader(
        config,
        # Skip since we may not have the data available.
        skip_norm_stats=True,
        num_batches=2,
        shuffle=True,
    )
    # Make sure that we can get the data config.
    assert loader.data_config().repo_id == config.data.repo_id

    batches = list(loader)

    assert len(batches) == 2

    for _, actions in batches:
        assert actions.shape == (config.batch_size, config.model.action_horizon, config.model.action_dim)
