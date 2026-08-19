from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("openpi")
zarr = pytest.importorskip("zarr")

from policy.FTP.inference import _load_norm_stats  # noqa: E402
from policy.FTP.inference import normalize_model_inputs  # noqa: E402
from policy.FTP.ftp1_config import build_train_config  # noqa: E402
from policy.FTP.observation_adapter import build_ftp1_model_inputs  # noqa: E402
from policy.FTP.validate_circle_2mm import _load_dataset  # noqa: E402


def test_online_inputs_match_training_loader_for_the_same_frame() -> None:
    dataset_path = (
        ROOT
        / "data/FTP/processed/ftp1_regular_insert_circle_2mm_v1/circle_2mm.zarr"
    )
    if not dataset_path.is_dir():
        pytest.skip("FTP-1 parity dataset is not available locally")

    config = build_train_config(batch_size=1, num_workers=0, val_num_workers=0)
    normalization = config.assets_dirs / config.repo_id
    domain_stats = _load_norm_stats(
        normalization
        / "InsertJocoCircle2mm/independent_norm_stats_all_t0_zscore.json"
    )
    shared_stats = _load_norm_stats(
        normalization / "share_norm_stats_all_t0_zscore.json"
    )
    root = zarr.open_group(str(dataset_path), mode="r")
    data = root["data"]
    index = 0
    inputs = build_ftp1_model_inputs(
        {
            "task": {
                "task_id": "regular_insert",
                "task_variant": "regular_insert_v1",
                "asset_id": "circle_clearance_2mm_rect_fixture_rlscale1p5_v2",
            },
            "state": {
                "joint_pos": np.asarray(data["right_arm_joints"][index]),
                "gripper_width": np.asarray(data["right_hand_joints"][index]),
                "wrist_wrench_processed": np.asarray(
                    data["right_tactile_data_grippertorque"][index, 0]
                ),
            },
            "images": {
                "front": np.asarray(data["camera_ego_rgb"][index]),
                "wrist": np.asarray(data["right_wrist_camera_rgb"][index]),
            },
        }
    )
    normalized = normalize_model_inputs(inputs, domain_stats, shared_stats)
    train_dataset, _, _ = _load_dataset()
    sample = train_dataset[index]

    np.testing.assert_allclose(normalized["state"], sample["state"], atol=1.0e-6)
    np.testing.assert_allclose(
        normalized["tactile"]["right_tactile_grippertorque"],
        sample["tactile"]["right_tactile_grippertorque"],
        atol=1.0e-6,
    )
    for model_key in ("camera_ego_rgb_0", "right_wrist_camera_rgb_0"):
        expected_image = inputs.images[model_key].astype(np.float32) / 255.0 * 2.0 - 1.0
        np.testing.assert_array_equal(expected_image, sample["image"][model_key])
    assert inputs.prompt == sample["prompt"]
