from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
h5py = pytest.importorskip("h5py")

from policy.ACT.data import ActHdf5Dataset  # noqa: E402
from policy.ACT.data import compute_normalization  # noqa: E402


def _write_episode(
    dataset_root: Path,
    episode_id: int,
    state: np.ndarray,
    action: np.ndarray,
) -> None:
    path = dataset_root / "episodes" / f"episode_{episode_id:06d}.hdf5"
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as root:
        observations = root.create_group("observations")
        observations.create_dataset("state", data=state)
        images = observations.create_group("images")
        shape = (len(state), 640, 640, 3)
        images.create_dataset("front", data=np.zeros(shape, dtype=np.uint8))
        images.create_dataset("wrist", data=np.full(shape, 255, dtype=np.uint8))
        root.create_dataset("action", data=action)


def test_normalization_uses_train_episodes_and_action_chunks_pad_neutrally(
    tmp_path: Path,
) -> None:
    train_state = np.stack(
        (np.ones(13, dtype=np.float32), np.full(13, 3.0, dtype=np.float32))
    )
    train_action = np.stack(
        (np.zeros(6, dtype=np.float32), np.ones(6, dtype=np.float32))
    )
    _write_episode(tmp_path, 0, train_state, train_action)
    _write_episode(
        tmp_path,
        1,
        np.full((1, 13), 100.0, dtype=np.float32),
        np.full((1, 6), 100.0, dtype=np.float32),
    )

    normalization = compute_normalization(tmp_path, [0])
    np.testing.assert_allclose(normalization["state_mean"], 2.0)
    np.testing.assert_allclose(normalization["action_mean"], 0.5)
    assert normalization["train_step_count"] == 2

    dataset = ActHdf5Dataset(tmp_path, [0], normalization, chunk_size=3)
    images, state, actions, is_pad = dataset[1]
    assert images.shape == (2, 3, 640, 640)
    np.testing.assert_allclose(images[0].numpy(), 0.0)
    np.testing.assert_allclose(images[1].numpy(), 1.0)
    np.testing.assert_allclose(state.numpy(), np.ones(13, dtype=np.float32))
    np.testing.assert_allclose(actions[0].numpy(), np.ones(6, dtype=np.float32))
    np.testing.assert_allclose(actions[1:].numpy(), 0.0)
    np.testing.assert_array_equal(is_pad.numpy(), [False, True, True])
