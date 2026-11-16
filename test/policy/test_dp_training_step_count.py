"""Exercise the vendored trainer loop with a cheap differentiable model."""

import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("pandas")
pytest.importorskip("diffusers")
pytest.importorskip("torchvision")

from policy.DP import robotwin_adapter  # noqa: F401
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.workspace import robotworkspace


class _Dataset(BaseImageDataset):
    def __init__(self, length=5):
        self.length = length

    def __len__(self):
        return self.length

    def get_normalizer(self):
        return None

    def get_validation_dataset(self):
        return _Dataset(0)

    def postprocess(self, batch, device):
        return batch


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.batches = 0

    def set_normalizer(self, normalizer):
        pass

    def compute_loss(self, batch):
        self.batches += 1
        return self.weight.square()

    def predict_action(self, observations):
        return {"action_pred": torch.zeros((1, 1, 7))}


@pytest.mark.parametrize(("limit", "expected"), [(1, 1), (3, 3), (None, 5)])
def test_truncated_epochs_count_each_training_batch_once(tmp_path, monkeypatch, limit, expected):
    monkeypatch.setattr(robotworkspace.hydra.utils, "instantiate", lambda _: _Dataset())
    monkeypatch.setattr(
        robotworkspace, "create_dataloader",
        lambda dataset, **kwargs: [
            {"obs": {}, "action": torch.zeros((1, 1, 7))}
            for _ in range(len(dataset))
        ],
    )
    cfg = OmegaConf.create({
        "head_camera_type": "front", "task": {"dataset": {}},
        "dataloader": {}, "val_dataloader": {},
        "training": {
            "seed": 0, "resume": False, "device": "cpu", "use_ema": False,
            "lr_scheduler": "constant", "lr_warmup_steps": 0, "num_epochs": 1,
            "gradient_accumulate_every": 1, "debug": False, "freeze_encoder": False,
            "tqdm_interval_sec": 1, "max_train_steps": limit, "max_val_steps": 1,
            "val_every": 1, "sample_every": 1, "checkpoint_every": 10,
        },
        "checkpoint": {"topk": {"monitor_key": "loss", "mode": "min", "k": 0}},
    })
    workspace = robotworkspace.RobotWorkspace.__new__(robotworkspace.RobotWorkspace)
    workspace.cfg = cfg
    workspace._output_dir = str(tmp_path)
    workspace.model = _Model()
    workspace.ema_model = None
    workspace.optimizer = torch.optim.SGD(workspace.model.parameters(), lr=0.1)
    workspace.global_step = 0
    workspace.epoch = 0
    workspace.run()
    assert workspace.global_step == workspace.model.batches == expected
    assert workspace.epoch == 1
    assert workspace.model.weight.item() < 1.0
