from __future__ import annotations

import numpy as np
from pathlib import Path
import pytest
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("openpi")

from openpi.models import model as openpi_model  # noqa: E402

from policy.pi05.openpi_adapter import InsertJocoInputs  # noqa: E402
from policy.pi05.openpi_adapter import InsertJocoOutputs  # noqa: E402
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


def test_openpi_train_config_uses_frozen_pi05_model() -> None:
    config = load_train_config(ROOT / "policy/pi05/configs/train_smoke.yaml")
    train_config = build_openpi_train_config(config)

    assert train_config.model.pi05 is True
    assert train_config.model.action_dim == 32
    assert train_config.model.action_horizon == 10
    assert train_config.model.max_token_len == 200
    assert train_config.model.discrete_state_input is True
    assert train_config.ema_decay is None
    assert train_config.batch_size == 32
    assert train_config.num_train_steps == 10


def test_openpi_train_config_propagates_disabled_state_input() -> None:
    config = load_train_config(ROOT / "policy/pi05/configs/train_8gpu.yaml")
    train_config = build_openpi_train_config(config)

    assert train_config.model.pi05 is True
    assert train_config.model.discrete_state_input is False
