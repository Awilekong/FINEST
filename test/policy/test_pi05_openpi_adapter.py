from __future__ import annotations

import numpy as np
from pathlib import Path
import pytest
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("openpi")

from openpi.models import model as openpi_model  # noqa: E402
from openpi import transforms  # noqa: E402

from policy.pi05.openpi_adapter import InsertJocoInputs  # noqa: E402
from policy.pi05.openpi_adapter import InsertJocoLeRobotDataConfig  # noqa: E402
from policy.pi05.openpi_adapter import InsertJocoOutputs  # noqa: E402
from policy.pi05.openpi_adapter import SelectDiscreteState  # noqa: E402
from policy.pi05.config import load_train_config  # noqa: E402
from policy.pi05.openpi_config import build_openpi_train_config  # noqa: E402


def test_insertjoco_inputs_maps_images_masks_state_and_actions() -> None:
    transform = InsertJocoInputs(model_type=openpi_model.ModelType.PI05)
    state = np.arange(13, dtype=np.float32)
    actions = np.arange(60, dtype=np.float32).reshape(10, 6)
    front = np.full((3, 8, 8), 0.25, dtype=np.float32)
    wrist = np.full((3, 8, 8), 0.75, dtype=np.float32)
    result = transform(
        {
            "observation/state": state,
            "observation/image": front,
            "observation/wrist_image": wrist,
            "actions": actions,
            "actions_is_pad": np.array([False] * 7 + [True] * 3),
            "prompt": "insert",
        }
    )

    np.testing.assert_array_equal(result["state"], state)
    np.testing.assert_array_equal(result["actions"], actions)
    assert "actions_is_pad" not in result
    assert result["image"]["base_0_rgb"].shape == (8, 8, 3)
    assert result["image"]["left_wrist_0_rgb"].shape == (8, 8, 3)
    assert not np.any(result["image"]["right_wrist_0_rgb"])
    assert result["image_mask"] == {
        "base_0_rgb": np.True_,
        "left_wrist_0_rgb": np.True_,
        "right_wrist_0_rgb": np.False_,
    }


def test_insertjoco_outputs_crops_only_padded_model_dimensions() -> None:
    actions = np.arange(2 * 10 * 32, dtype=np.float32).reshape(2, 10, 32)
    result = InsertJocoOutputs()({"actions": actions})
    np.testing.assert_array_equal(result["actions"], actions[..., :6])


def test_discrete_state_selection_keeps_only_normalized_joint_positions() -> None:
    transform = SelectDiscreteState(state_dim=7)
    joint = np.linspace(-1.0, 1.0, 7, dtype=np.float32)
    first = transform(
        {"state": np.concatenate([joint, np.full(6, -0.75, dtype=np.float32)])}
    )
    second = transform(
        {"state": np.concatenate([joint, np.full(6, 0.75, dtype=np.float32)])}
    )

    np.testing.assert_array_equal(first["state"], joint)
    np.testing.assert_array_equal(first["state"], second["state"])


def test_joint_state_selection_precedes_standard_model_transforms(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    marker = object()

    class _ModelTransformFactory:
        def __call__(self, _model_config):
            return transforms.Group(inputs=[marker])

    monkeypatch.setattr(
        "policy.pi05.openpi_adapter.openpi_config.ModelTransformFactory",
        _ModelTransformFactory,
    )
    data_factory = InsertJocoLeRobotDataConfig(
        repo_id="test/dataset",
        discrete_state_dim=7,
    )
    model_config = SimpleNamespace(
        model_type=openpi_model.ModelType.PI05,
        discrete_state_input=True,
    )

    data_config = data_factory.create(tmp_path, model_config)

    assert isinstance(data_config.model_transforms.inputs[0], SelectDiscreteState)
    assert data_config.model_transforms.inputs[0].state_dim == 7
    assert data_config.model_transforms.inputs[1] is marker


def test_openpi_train_config_uses_frozen_pi05_model() -> None:
    config = load_train_config(ROOT / "policy/pi05/configs/train_smoke.yaml")
    train_config = build_openpi_train_config(config)

    assert train_config.model.pi05 is True
    assert train_config.model.action_dim == 32
    assert train_config.model.action_horizon == 10
    assert train_config.model.max_token_len == 200
    assert train_config.model.discrete_state_input is True
    assert train_config.data.discrete_state_dim == 7
    assert train_config.ema_decay is None
    assert train_config.ema_rank == 0
    assert train_config.batch_size == 32
    assert train_config.num_train_steps == 10


def test_openpi_train_config_propagates_joint_state_input() -> None:
    config = load_train_config(ROOT / "policy/pi05/configs/train_8gpu.yaml")
    train_config = build_openpi_train_config(config)

    assert train_config.model.pi05 is True
    assert train_config.model.discrete_state_input is True
    assert train_config.data.discrete_state_dim == 7
    assert train_config.ema_decay == pytest.approx(0.999)
    assert train_config.ema_rank == 1
