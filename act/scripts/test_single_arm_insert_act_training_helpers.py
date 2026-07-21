from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
ACT_ROOT = REPO_ROOT / "act/third_party/robotwin/ACT"
ACT_DATASET_ROOT = REPO_ROOT / "act/datasets/processed/single_arm_insert_act_640_target100_all_train"
ACT_CONFIG_PATH = REPO_ROOT / "act/configs/train_single_arm_insert_act.yaml"
sys.path.insert(0, str(REPO_ROOT / "act/scripts"))

from single_arm_insert_act_training import resolve_act_training_config  # noqa: E402


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_formal_training_config_contracts() -> None:
    act = resolve_act_training_config(_load_yaml(ACT_CONFIG_PATH), has_validation=False)

    assert act["dataset"]["state_dim"] == 13
    assert act["dataset"]["action_dim"] == 6
    assert act["dataset"]["image_shape"] == [3, 640, 640]
    assert "split_path" not in act["dataset"]
    assert act["dataset"]["camera_names"] == ["front", "wrist"]
    assert act["temporal"]["chunk_size"] == 16
    assert act["model"]["image_encoder"]["share_across_cameras"] is True
    assert act["augmentation"] == {"random_crop": False, "color_jitter": False}
    assert act["optimization"]["micro_batch_size"] == 8
    assert act["optimization"]["gradient_accumulation_steps"] == 1
    assert act["optimization"]["effective_batch_size"] == 8
    assert act["training"]["precision"] == "fp32"
    assert act["training"]["validation_precision"] == "fp32"
    assert act["training"]["validation_enabled"] is False
    assert act["training"]["save_best"] is False
    assert act["training"]["num_workers"] == 4


def test_act_indexes_every_all_train_step_deterministically() -> None:
    sys.path.insert(0, str(ACT_ROOT))
    from utils import load_data

    train_loader, val_loader, stats, _ = load_data(
        str(ACT_DATASET_ROOT / "act"),
        ["front", "wrist"],
        1,
        1,
        16,
        [3, 640, 640],
    )

    split = json.loads((ACT_DATASET_ROOT / "split.json").read_text(encoding="utf-8"))
    expected_steps = sum(
        int(item["converted_length"])
        for item in split["episodes"]
        if item["split"] == "train"
    )
    assert len(train_loader.dataset) == expected_steps
    assert val_loader is None
    assert stats["train_step_count"] == expected_steps
    assert len(stats["train_episode_ids"]) == 100
    assert len(set(train_loader.dataset.sample_index)) == expected_steps
    assert stats["qpos_mean"].shape == (7,)
    assert stats["wrench_mean"].shape == (6,)
    assert stats["state_mean"].shape == (13,)
    assert stats["action_mean"].shape == (6,)

    first = train_loader.dataset[0]
    repeated = train_loader.dataset[0]
    assert all(torch.equal(left, right) for left, right in zip(first, repeated))
    assert tuple(first[0].shape) == (2, 3, 640, 640)
    assert tuple(first[1].shape) == (13,)
    assert tuple(first[2].shape) == (16, 6)
    assert tuple(first[3].shape) == (16,)

    episode_id, start_ts = train_loader.dataset.sample_index[0]
    with h5py.File(ACT_DATASET_ROOT / "act" / f"episode_{episode_id:06d}.hdf5", "r") as root:
        expected_state = np.concatenate(
            [
                root["observations/qpos"][start_ts],
                root["observations/wrist_wrench_processed"][start_ts],
            ]
        )
        expected_action = root["action"][start_ts : start_ts + 16]
    state = first[1].numpy() * stats["state_std"] + stats["state_mean"]
    action = first[2].numpy() * stats["action_std"] + stats["action_mean"]
    valid_steps = int((~first[3]).sum())
    np.testing.assert_allclose(state, expected_state, atol=1e-6)
    np.testing.assert_allclose(action[:valid_steps], expected_action, atol=1e-6)

    tail = train_loader.dataset[-1]
    assert int((~tail[3]).sum()) == 1
    np.testing.assert_array_equal(tail[2][1:].numpy(), np.zeros((15, 6), dtype=np.float32))


if __name__ == "__main__":
    tests = [
        test_formal_training_config_contracts,
        test_act_indexes_every_all_train_step_deterministically,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
